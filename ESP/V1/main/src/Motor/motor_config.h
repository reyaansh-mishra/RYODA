/*
 * main/src/Motor/motor_config.h
 * Motor implementation: TB6612FNG + two N20 micro gearmotors (differential drive).
 * By Reyaansh Mishra
 *
 * EVERYTHING hardware/unknown is a #define. Values below are PLACEHOLDERS:
 * measure/verify your N20 + wheels + TB6612FNG wiring and set them.
 * Motion semantics follow main/src/MsgProto/MessageProtocol.h (TYPE_MOVE mm /
 * TYPE_TURN degrees; signed int32; turn in place).
 *
 * OPEN LOOP: no encoder. Accuracy is calibration-based, "reasonable range",
 * not a hard +-1deg/+-1cm guarantee. See motor_task.cpp / motion.cpp.
 */

#pragma once

/* ============================ GPIO PINS (TB6612FNG -> ESP32-S3) ============================
 * Target ESP32-S3. AVOID strapping pins 0,3,45,46; USB-Serial-JTAG 19,20; flash 26-32;
 * PSRAM 33-38 (this build has CONFIG_SPIRAM_MODE_QUAD=y); UART0 console 43,44.
 * Remap to whatever is free on your board. Motor A = LEFT wheel, motor B = RIGHT wheel
 * (verify physical mounting; see MOTOR_INVERT_* below).
 */
#define MOTOR_PWMA_PIN          4       /* -> TB6612 PWMA (LEDC_CH_LEFT)  */
#define MOTOR_AIN1_PIN          5       /* -> TB6612 AIN1                 */
#define MOTOR_AIN2_PIN          6       /* -> TB6612 AIN2                 */
#define MOTOR_PWMB_PIN          7       /* -> TB6612 PWMB (LEDC_CH_RIGHT) */
#define MOTOR_BIN1_PIN          8       /* -> TB6612 BIN1                 */
#define MOTOR_BIN2_PIN          9       /* -> TB6612 BIN2                 */
#define MOTOR_STBY_PIN          10      /* -> TB6612 STBY: HIGH=run, LOW=standby */

/* ============================ ELECTRICAL (not GPIOs; recorded for wiring) ============================
 * TB6612FNG: VCC logic 2.7-5.5V -> ESP32-S3 3V3; VM motor 4.5-13.5V SEPARATE rail; COMMON GND;
 * decoupling at VM (bulk + 100nF); ~1A continuous / ~3.2A peak per channel; NO fault pin.
 * Verify your N20 stall current < 1A/channel; never leave a wheel stalled. Motor PWM does not
 * run on 3V3 logic; motors run on VM. (Nothing here is measured by this code.)
 */
#define MOTOR_LOGIC_VCC_VOLTS   3.3
#define MOTOR_VM_VOLTS          6.0     /* N20 variant dependent; VERIFY datasheet          */
#define MOTOR_STALL_CURRENT_A   1.0     /* informational only; not sensed. VERIFY N20 value. */

/* ============================ PWM (LEDC on ESP32-S3) ============================ */
#define MOTOR_PWM_FREQ_HZ           20000   /* inaudible; fine for N20 + TB6612FNG            */
#define MOTOR_PWM_RESOLUTION_BITS   10      /* hardware duty 0..(2^bits-1)                    */
#define MOTOR_LEDC_RESOLUTION       LEDC_TIMER_10_BIT
#define MOTOR_LEDC_MODE             LEDC_LOW_SPEED_MODE   /* ESP32-S3 has no high-speed mode  */
#define MOTOR_LEDC_TIMER            LEDC_TIMER_0
#define MOTOR_LEDC_CH_LEFT          LEDC_CHANNEL_0
#define MOTOR_LEDC_CH_RIGHT         LEDC_CHANNEL_1
#define MOTOR_LEDC_CLK              LEDC_AUTO_CLK

/* signed duty model: -MOTOR_DUTY_MAX..+MOTOR_DUTY_MAX maps to reverse..forward full PWM */
#define MOTOR_DUTY_MAX              1000
#define MOTOR_MIN_DUTY              60      /* nonzero outputs clamped up to beat stiction    */
#define MOTOR_MAX_DUTY              900     /* leave headroom                                 */
#define CRUISE_DUTY                 500     /* duty at calibrated cruise speed (k==1)         */
#define MOTOR_END_BRAKE             1       /* short-brake (IN1=IN2=1) at end vs coast        */

/* ============================ DIRECTION / SIGN ============================ */
#define MOTOR_INVERT_LEFT           0       /* swap left wheel polarity (mounting)            */
#define MOTOR_INVERT_RIGHT          0       /* swap right wheel polarity (mounting)           */
#define MOTOR_MOVE_INVERT           0       /* +distance=forward by default; 1 to invert      */
#define MOTOR_TURN_INVERT           0       /* +degrees=CCW(left) by default; 1 for +ve=right */

/* ============================ N20 MOTOR (unknown -> VERIFY) ============================ */
#define N20_GEAR_RATIO              100.0   /* e.g. 30/50/100/150/200/298:1; datasheet VERIFY */
#define N20_RATED_VOLTS             6.0     /* N20 variant dependent                          */
/* plain N20 assumed: NO encoder. (Encoder variants can later upgrade to closed loop.)        */

/* ============================ GEOMETRY + CALIBRATION ============================
 * Geometry gives an INITIAL estimate only. For best open-loop accuracy, set the empirical
 * CAL_* / *_MM_PER_SEC / *_DEG_PER_SEC values from a calibration run (see motion.cpp notes).
 * Nothing here is measured automatically. */
#define WHEEL_DIAMETER_MM           30.0    /* VERIFY                                         */
#define TRACK_WIDTH_MM              90.0    /* wheel separation; VERIFY                       */
#define TRACK_WIDTH_EFF_MM          TRACK_WIDTH_MM  /* effective; set from 360deg calibration */

/* robot-level cruise speed at CRUISE_DUTY (k==1); measure on your surface. */
#define MOVE_MM_PER_SEC             100.0   /* straight speed at CRUISE_DUTY; calibrate       */
#define TURN_DEG_PER_SEC            90.0    /* in-place angular speed at CRUISE_DUTY; calib.  */

/* empirical corrections (1.0 = no correction) */
#define CAL_MM_SCALE                1.0     /* straight distance correction                   */
#define CAL_TURN_SCALE              1.0     /* angle correction                               */
#define CAL_LEFT_RIGHT_TRIM         1.0     /* global left/right trim                         */
#define K_LEFT                      1.0     /* per-side duty scale, left                      */
#define K_RIGHT                     1.0     /* per-side duty scale, right                     */

/* ============================ MOTION PROFILE + LIMITS ============================ */
#define MOTION_ACCEL_MM_S2          200.0   /* straight accel/decel (robot mm/s^2)            */
#define MOTION_ACCEL_DEG_S2         180.0   /* in-place angular accel/decel (deg/s^2)         */
#define MOTION_MAX_SPEED_MM_S       MOVE_MM_PER_SEC   /* cruise cap; lower = smoother/accurate*/
#define MOTION_MAX_TURN_DEG_S       TURN_DEG_PER_SEC
#define SETTLE_MS                   50      /* brake + dwell after profile before SUCCESS     */

/* accuracy target reference (NOT enforced in open loop; no feedback to measure against) */
#define MOTOR_TOLERANCE_MM          10      /* +-1 cm goal; depends on calibration/traction   */
#define MOTOR_TOLERANCE_DEG         1       /* +-1 deg goal; depends on calibration/traction  */

/* per-move timeout (scaled by size) */
#define MOTION_TIMEOUT_BASE_MS      1000
#define MOTION_TIMEOUT_PER_MM       20
#define MOTION_TIMEOUT_PER_DEG      10
#define MOTION_TIMEOUT_MARGIN_MS    500

/* ============================ CONCURRENCY + SAFETY ============================ */
#define MOTOR_BUSY_POLICY_REJECT    1       /* reject new motion w/ NOT_ACCEPTED while busy; else queue */
#define MOTOR_QUEUE_LEN             8
#define MOTOR_STANDBY_WHEN_IDLE     0       /* drop STBY low when idle                        */
#define MOTOR_TASK_STACK            4096
#define MOTOR_TASK_PRIORITY         6       /* mic_task uses 5                                */
#define CONTROL_LOOP_HZ             100     /* profile update rate (FreeRTOS tick=100Hz here) */

/* ============================ OPEN-LOOP TRADEOFF ============================
 * Without an encoder, SUCCESS == profile executed, NOT measured arrival. Reasonable accuracy
 * needs: calibrated speeds + scales, symmetric profile, brake-at-end, settle, stable motor
 * voltage, adequate traction, nothing stalling. Error accumulates across successive moves.
 * Adding an encoder N20 later can upgrade this same seam to closed loop. */
