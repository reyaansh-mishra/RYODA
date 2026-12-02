/*
 * main/includes/motor.h
 * Motor implementation: TB6612FNG + two N20 micro gearmotors (differential drive).
 * Open-loop timed control; moves according to main/src/MsgProto/MessageProtocol.h.
 * By Reyaansh Mishra
 *
 * C-safe public API (implemented in C++; struct MESSAGE is defined in the C++-only
 * canonical header src/MsgProto/MessageProtocol.h, forward-declared here).
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct MESSAGE;     /* defined in src/MsgProto/MessageProtocol.h (C++-only) */

/* called from app_main: init TB6612FNG + LEDC + create command queue. Call once. */
void motor_init(void);

/* FreeRTOS task target (xTaskCreate(motor_task, "motor_task", ...)). Owns motion + replies. */
void motor_task(void* params /* UNUSED */);

/*
 * "run": transport-agnostic motion entry, called from wherever MESSAGEs come from.
 *   TYPE_MOVE -> move `distance` mm (+forward / -backward) straight
 *   TYPE_TURN -> turn `degrees` in place (+CCW/left / -CW/right; see MOTOR_TURN_INVERT)
 *   TYPE_REPLY -> ignored
 * Emits TYPE_REPLY(STATUS_ACCEPTED) then TYPE_REPLY(STATUS_SUCCESS/STATUS_FAIL),
 * or TYPE_REPLY(STATUS_NOT_ACCEPTED) if rejected; `id` echoed. See motor_task.cpp.
 */
void motor_run(const struct MESSAGE* msg);
void motor_on_message(const struct MESSAGE* msg);   /* alias for motor_run */

/* outbound reply sink; receives a TYPE_REPLY MESSAGE (transport undefined -> wire it up). */
typedef void (*motor_reply_fn)(const struct MESSAGE* reply);
void motor_set_reply_sink(motor_reply_fn fn);

/* safety: brake both wheels + standby; clears busy. */
void motor_emergency_stop(void);
void motor_stop(void);
bool motor_is_busy(void);

#ifdef __cplusplus
} /* extern "C" */
#endif
