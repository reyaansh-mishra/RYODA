/*
 * main/src/Motor/TB6612.cpp
 * TB6612FNG dual H-bridge driver (two N20 motors), PWM via LEDC on ESP32-S3.
 * By Reyaansh Mishra
 */

#include "TB6612.h"

#include <stdlib.h>

#include <driver/gpio.h>
#include <driver/ledc.h>

#include "motor_config.h"

namespace tb6612 {

namespace {

constexpr uint32_t kHwDutyMax = (1u << MOTOR_PWM_RESOLUTION_BITS) - 1u;

enum Ch : int { kLeft = 0, kRight = 1 };

struct Channel {
        ledc_channel_t ledc;
        gpio_num_t     in1;
        gpio_num_t     in2;
        bool           invert;      /* swap polarity (mounting) */
        int            last_sign;   /* -1/0/+1, for glitch-safe reversal */
};

Channel s_ch[2];
gpio_num_t s_stby = GPIO_NUM_NC;
bool s_inited = false;
bool s_standby_on = false;

inline int clamp_int(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

void set_in(Channel& c, bool in1, bool in2) {
        gpio_set_level(c.in1, in1 ? 1 : 0);
        gpio_set_level(c.in2, in2 ? 1 : 0);
}

void set_hw_duty(ledc_channel_t ch, uint32_t hw) {
        ledc_set_duty(MOTOR_LEDC_MODE, ch, hw);
        ledc_update_duty(MOTOR_LEDC_MODE, ch);
}

void drive(Channel& c, int signed_duty) {
        signed_duty = clamp_int(signed_duty, -MOTOR_DUTY_MAX, MOTOR_DUTY_MAX);
        if (c.invert) signed_duty = -signed_duty;

        int sign = signed_duty > 0 ? 1 : (signed_duty < 0 ? -1 : 0);
        int mag  = signed_duty < 0 ? -signed_duty : signed_duty;

        /* clamp nonzero magnitude into [MOTOR_MIN_DUTY, MOTOR_MAX_DUTY] */
        if (sign != 0) {
                if (mag < MOTOR_MIN_DUTY) mag = MOTOR_MIN_DUTY;
                if (mag > MOTOR_MAX_DUTY) mag = MOTOR_MAX_DUTY;
        } else {
                mag = 0;
        }

        /* glitch-safe reversal: kill duty, switch direction, then drive */
        if (sign != c.last_sign) {
                set_hw_duty(c.ledc, 0);
                if (sign == 0) {
                        set_in(c, false, false);            /* coast */
                } else if (sign > 0) {
                        set_in(c, true, false);             /* forward */
                } else {
                        set_in(c, false, true);             /* reverse */
                }
                c.last_sign = sign;
        }

        uint32_t hw = (uint32_t)(((uint64_t)mag * kHwDutyMax) / (uint32_t)MOTOR_DUTY_MAX);
        set_hw_duty(c.ledc, hw);
}

void brake(Channel& c) {
        set_hw_duty(c.ledc, 0);
        set_in(c, true, true);          /* short brake */
        set_hw_duty(c.ledc, kHwDutyMax);
        c.last_sign = 0;
}

} /* anonymous namespace */

bool init() {
        /* STBY + direction outputs; start safe: duty 0, coast, standby */
        s_stby = (gpio_num_t)MOTOR_STBY_PIN;

        int outs[] = { MOTOR_STBY_PIN, MOTOR_AIN1_PIN, MOTOR_AIN2_PIN, MOTOR_BIN1_PIN, MOTOR_BIN2_PIN };
        for (int pin : outs) {
                gpio_reset_pin((gpio_num_t)pin);
                gpio_set_direction((gpio_num_t)pin, GPIO_MODE_OUTPUT);
                gpio_set_level((gpio_num_t)pin, 0);
        }

        s_ch[kLeft]  = { (ledc_channel_t)MOTOR_LEDC_CH_LEFT,  (gpio_num_t)MOTOR_AIN1_PIN, (gpio_num_t)MOTOR_AIN2_PIN,  MOTOR_INVERT_LEFT  != 0, 0 };
        s_ch[kRight] = { (ledc_channel_t)MOTOR_LEDC_CH_RIGHT, (gpio_num_t)MOTOR_BIN1_PIN, (gpio_num_t)MOTOR_BIN2_PIN,  MOTOR_INVERT_RIGHT != 0, 0 };

        /* PWM pins: let LEDC own them */
        gpio_reset_pin((gpio_num_t)MOTOR_PWMA_PIN);
        gpio_reset_pin((gpio_num_t)MOTOR_PWMB_PIN);

        ledc_timer_config_t timer = {};
        timer.speed_mode      = MOTOR_LEDC_MODE;
        timer.timer_num       = MOTOR_LEDC_TIMER;
        timer.duty_resolution = (ledc_timer_bit_t)MOTOR_LEDC_RESOLUTION;
        timer.freq_hz         = MOTOR_PWM_FREQ_HZ;
        timer.clk_cfg         = (ledc_clk_cfg_t)MOTOR_LEDC_CLK;
        if (ledc_timer_config(&timer) != ESP_OK) return false;

        const int pwm_pins[2]   = { MOTOR_PWMA_PIN, MOTOR_PWMB_PIN };
        const int ledc_chs[2]   = { MOTOR_LEDC_CH_LEFT, MOTOR_LEDC_CH_RIGHT };
        for (int i = 0; i < 2; i++) {
                ledc_channel_config_t ch = {};
                ch.gpio_num   = pwm_pins[i];
                ch.speed_mode = MOTOR_LEDC_MODE;
                ch.channel    = (ledc_channel_t)ledc_chs[i];
                ch.timer_sel  = MOTOR_LEDC_TIMER;
                ch.duty       = 0;
                ch.hpoint     = 0;
                if (ledc_channel_config(&ch) != ESP_OK) return false;
        }

        set_hw_duty((ledc_channel_t)MOTOR_LEDC_CH_LEFT, 0);
        set_hw_duty((ledc_channel_t)MOTOR_LEDC_CH_RIGHT, 0);

        s_inited = true;
        standby(true);                  /* release standby -> run */
        return true;
}

void set_left(int signed_duty)  { if (s_inited) drive(s_ch[kLeft],  signed_duty); }
void set_right(int signed_duty) { if (s_inited) drive(s_ch[kRight], signed_duty); }
void set_left_right(int left_signed, int right_signed) { set_left(left_signed); set_right(right_signed); }

void coast_left()  { if (s_inited) drive(s_ch[kLeft], 0); }
void coast_right() { if (s_inited) drive(s_ch[kRight], 0); }
void coast_all()   { coast_left(); coast_right(); }

void brake_left()  { if (s_inited) brake(s_ch[kLeft]); }
void brake_right() { if (s_inited) brake(s_ch[kRight]); }
void brake_all()   { brake_left(); brake_right(); }

void release_brake() {
        if (!s_inited) return;
        set_hw_duty(s_ch[kLeft].ledc, 0);
        set_hw_duty(s_ch[kRight].ledc, 0);
        set_in(s_ch[kLeft], false, false);
        set_in(s_ch[kRight], false, false);
        s_ch[kLeft].last_sign = 0;
        s_ch[kRight].last_sign = 0;
}

void standby(bool enable) {
        if (s_stby == GPIO_NUM_NC) return;
        gpio_set_level(s_stby, enable ? 1 : 0);
        s_standby_on = enable;
}

bool standby() { return s_standby_on; }

void emergency_stop() {
        if (s_inited) { brake_all(); release_brake(); }
        standby(false);
}

} /* namespace tb6612 */
