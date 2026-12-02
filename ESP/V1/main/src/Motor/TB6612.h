/*
 * main/src/Motor/TB6612.h
 * TB6612FNG dual H-bridge driver (two N20 motors), PWM via LEDC.
 * By Reyaansh Mishra
 *
 * Truth table (per channel, STBY=HIGH). PWM duty scales output; PWMx=LOW -> coast.
 *   PWMx=HIGH: IN1=H,IN2=L forward | IN1=L,IN2=H reverse | IN1=H,IN2=H short-brake | IN1=L,IN2=L coast
 * STBY=LOW -> all outputs Hi-Z (standby).
 * Direction-change order: duty=0 -> set INs -> ramp duty. Pins from motor_config.h.
 */

#pragma once

#include <stdint.h>

namespace tb6612 {

bool init();                            /* pins + LEDC timer/channels + STBY=HIGH; false on error */

/* signed duty -1000..1000 (k*...); 0 = coast; clamps to +-MOTOR_MAX_DUTY, nonzero to >=MOTOR_MIN_DUTY */
void set_left(int signed_duty);
void set_right(int signed_duty);
void set_left_right(int left_signed, int right_signed);

void coast_left();                      /* duty 0 (Hi-Z outputs) */
void coast_right();
void coast_all();

void brake_left();                      /* short brake: IN1=IN2=1, full PWM */
void brake_right();
void brake_all();
void release_brake();                   /* duty 0 after brake */

void standby(bool enable);              /* STBY pin */
bool standby();

void emergency_stop();                  /* brake_all + release + standby(LOW) */

} /* namespace tb6612 */
