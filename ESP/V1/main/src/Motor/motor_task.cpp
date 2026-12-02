/*
 * main/src/Motor/motor_task.cpp
 * FreeRTOS motion task: MESSAGE(TYPE_MOVE/TYPE_TURN) -> open-loop motion on TB6612FNG + N20,
 * TYPE_REPLY(STATUS_ACCEPTED -> STATUS_SUCCESS/STATUS_FAIL), id echoed.
 * By Reyaansh Mishra
 *
 * REQUIREMENTS HONORED (see main/src/MsgProto/MessageProtocol.h):
 *   - moves according to protocol: TYPE_MOVE distance mm / TYPE_TURN degrees, signed int32
 *   - turn in place; +distance=forward; +degrees=CCW/left (MOTOR_*_INVERT to flip)
 *   - STATUS_ACCEPTED when accepted; STATUS_SUCCESS when the op finishes; STATUS_FAIL on
 *     failure/timeout; STATUS_NOT_ACCEPTED when rejected. No partial progress.
 *   - transport-agnostic "run": motor_run(msg); outbound replies via motor_set_reply_sink.
 * OPEN LOOP: SUCCESS == profile executed, not measured arrival. Reasonable accuracy via
 * calibration (motor_config.h). No encoder / no closed loop. (Encoder N20 could upgrade.)
 */

#include "motor.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "esp_log.h"
#include "esp_timer.h"

#if CONFIG_ESP_TASK_WDT
#include "esp_task_wdt.h"
#endif

#include <MessageProtocol.h>            /* canonical TYPE/STATUS/MESSAGE + encode/decode */

#include "TB6612.h"
#include "motion.h"
#include "motor_config.h"

namespace {

constexpr const char* kTag = "motor";

struct MotorCommand {
        enum TYPE type;     /* TYPE_MOVE or TYPE_TURN */
        id_t      id;       /* echoed in TYPE_REPLY    */
        int32_t   value;    /* millimeters or degrees  */
};

QueueHandle_t s_queue = nullptr;
motor_reply_fn s_reply = nullptr;

volatile bool s_busy = false;
volatile bool s_abort = false;      /* set by motor_emergency_stop */

inline void wdt_reset() {
#if CONFIG_ESP_TASK_WDT
        esp_task_wdt_reset();
#endif
}

/* emit TYPE_REPLY(id, status) to the reply sink (if any) */
void emit_status(id_t id, enum STATUS status) {
        struct MESSAGE reply {};
        reply.type = TYPE_REPLY;
        reply.id = id;
        reply.status = status;
        if (s_reply) s_reply(&reply);
}

inline void apply_duty(int dir_left, int dir_right, double k, int cruise) {
        /* per-side trim; driver clamps magnitude + applies inversion */
        double kL = k * (double)K_LEFT;
        double kR = k * (double)K_RIGHT * (double)CAL_LEFT_RIGHT_TRIM;

        int dl = dir_left  * (int)lround(kL * (double)cruise);
        int dr = dir_right * (int)lround(kR * (double)cruise);

        tb6612::set_left_right(dl, dr);
}

/* run one open-loop motion; returns STATUS_SUCCESS / STATUS_FAIL */
enum STATUS run_motion(const MotorCommand& cmd) {
        motion::MotionParams p =
                (cmd.type == TYPE_MOVE) ? motion::motion_move(cmd.value)
                                        : motion::motion_turn(cmd.value);

        /* zero-size motion: no-op success */
        if (p.distance <= 0.0 || p.dir_left == 0 || p.dir_right == 0) {
                return STATUS_SUCCESS;
        }

        motion::Trapezoid tz = motion::make_trapezoid(p.distance, p.v_cruise, p.accel);
        if (tz.T <= 0.0) return STATUS_SUCCESS;

        /* scale-aware timeout */
        int64_t size_timeout_ms =
                (cmd.type == TYPE_MOVE)
                        ? (int64_t)(p.distance * (double)MOTION_TIMEOUT_PER_MM)
                        : (int64_t)(p.distance * (double)MOTION_TIMEOUT_PER_DEG);
        int64_t timeout_ms = (int64_t)(tz.T * 1000.0) + size_timeout_ms +
                             MOTION_TIMEOUT_BASE_MS + MOTION_TIMEOUT_MARGIN_MS;

        tb6612::standby(true);          /* ensure running */

        const TickType_t period = [] {
                TickType_t p = pdMS_TO_TICKS(1000 / CONTROL_LOOP_HZ);
                return p ? p : (TickType_t)1;
        }();

        const int64_t start_us = esp_timer_get_time();
        const int64_t deadline_us = start_us + (int64_t)(tz.T * 1e6) + timeout_ms * 1000;

        TickType_t next = xTaskGetTickCount();
        enum STATUS result = STATUS_SUCCESS;

        for (;;) {
                int64_t now_us = esp_timer_get_time();
                double t = (double)(now_us - start_us) / 1e6;

                if (s_abort) { result = STATUS_FAIL; break; }

                if (t >= tz.T) break;                                   /* profile complete */

                if (now_us > deadline_us) {                             /* safety timeout */
                        ESP_LOGW(kTag, "motion timeout (id=%u)", (unsigned)cmd.id);
                        result = STATUS_FAIL; break;
                }

                double k = motion::trapezoid_k(tz, t);
                apply_duty(p.dir_left, p.dir_right, k, CRUISE_DUTY);

                vTaskDelayUntil(&next, period);
                wdt_reset();
        }

        /* ---- end of move: stop + brake + settle ---- */
        apply_duty(0, 0, 0.0, CRUISE_DUTY);
        tb6612::coast_all();

#if MOTOR_END_BRAKE
        if (!s_abort) {
                tb6612::brake_all();
                /* settle while braking */
                TickType_t settle = pdMS_TO_TICKS(SETTLE_MS);
                if (settle) vTaskDelay(settle); else vTaskDelay(1);
                wdt_reset();
                tb6612::release_brake();
        }
#else
        TickType_t settle = pdMS_TO_TICKS(SETTLE_MS);
        if (settle) vTaskDelay(settle); else vTaskDelay(1);
        wdt_reset();
#endif

        if (s_abort) result = STATUS_FAIL;
        return result;
}

} /* anonymous namespace */

extern "C" void motor_init(void) {
        if (!tb6612::init()) {
                ESP_LOGE(kTag, "TB6612 init failed");
        }
        s_queue = xQueueCreate(MOTOR_QUEUE_LEN, sizeof(MotorCommand));
        if (!s_queue) ESP_LOGE(kTag, "queue create failed");
        s_busy = false;
        s_abort = false;
}

extern "C" void motor_task(void* /*params*/) {
#if CONFIG_ESP_TASK_WDT
        esp_task_wdt_add(NULL);
#endif
        for (;;) {
                MotorCommand cmd{};
                if (s_queue && xQueueReceive(s_queue, &cmd, pdMS_TO_TICKS(200)) == pdTRUE) {
                        s_abort = false;
                        s_busy = true;

                        enum STATUS st = run_motion(cmd);
                        emit_status(cmd.id, st);

                        s_busy = false;
#if MOTOR_STANDBY_WHEN_IDLE
                        tb6612::standby(false);
#endif
                }
                wdt_reset();
        }
}

extern "C" void motor_run(const struct MESSAGE* msg) { motor_on_message(msg); }

extern "C" void motor_on_message(const struct MESSAGE* msg) {
        if (!msg) return;

        /* ignore inbound replies */
        if (msg->type == TYPE_REPLY) return;

        /* unknown types are rejected */
        if (msg->type != TYPE_MOVE && msg->type != TYPE_TURN) {
                emit_status(msg->id, STATUS_NOT_ACCEPTED);
                return;
        }

        int32_t value = (msg->type == TYPE_MOVE) ? msg->distance : msg->degrees;

        /* reject unrepresentable extreme; (INT32_MIN can't be magnitude-normalized) */
        if (value == INT32_MIN) { emit_status(msg->id, STATUS_NOT_ACCEPTED); return; }

        if (!s_queue) { emit_status(msg->id, STATUS_NOT_ACCEPTED); return; }

#if MOTOR_BUSY_POLICY_REJECT
        if (s_busy || uxQueueMessagesWaiting(s_queue)) { emit_status(msg->id, STATUS_NOT_ACCEPTED); return; }
#endif

        MotorCommand cmd{ msg->type, msg->id, value };

        if (xQueueSend(s_queue, &cmd, 0) != pdTRUE) {
                emit_status(msg->id, STATUS_NOT_ACCEPTED);              /* queue full */
                return;
        }

        emit_status(msg->id, STATUS_ACCEPTED);                          /* accepted */
}

extern "C" void motor_set_reply_sink(motor_reply_fn fn) { s_reply = fn; }

extern "C" void motor_emergency_stop(void) {
        s_abort = true;
        tb6612::emergency_stop();
        if (s_queue) xQueueReset(s_queue);
        s_busy = false;
}

extern "C" void motor_stop(void) {
        s_abort = true;
        tb6612::brake_all();
        tb6612::release_brake();
        if (s_queue) xQueueReset(s_queue);
        s_busy = false;
}

extern "C" bool motor_is_busy(void) { return s_busy; }
