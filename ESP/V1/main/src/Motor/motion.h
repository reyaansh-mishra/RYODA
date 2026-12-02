/*
 * main/src/Motor/motion.h
 * Pure kinematics + trapezoidal velocity profile (no ESP-IDF; unit-testable).
 * Open-loop: robot-level distance -> time shaping; both wheels share k(t), per-wheel sign.
 * By Reyaansh Mishra
 */

#pragma once

#include <stdint.h>

namespace motion {

/* symmetric trapezoidal profile over total magnitude D (mm or deg), cruise V, accel A */
struct Trapezoid {
        double D;       /* total magnitude                         */
        double V;       /* requested cruise                        */
        double A;       /* accel/decel                             */
        double Vpeak;   /* actual peak (=V, or <V for triangular)  */
        double t_a;     /* accel time                              */
        double t_c;     /* cruise time                             */
        double T;       /* total time                              */
};

Trapezoid make_trapezoid(double distance, double v_cruise, double accel);

/* normalized speed k in [0,1] at time t (seconds); distance-preserving */
double trapezoid_k(const Trapezoid& tz, double t);

/* ---- signed robot-level motion params (after calibration + inversion) ---- */
struct MotionParams {
        double distance;    /* magnitude to traverse (mm for move, deg for turn) */
        double v_cruise;    /* robot cruise speed (mm/s or deg/s)                */
        double accel;       /* robot accel (mm/s^2 or deg/s^2)                   */
        int    dir_left;    /* -1/+1 wheel sign, left                            */
        int    dir_right;   /* -1/+1 wheel sign, right                           */
};

MotionParams motion_move(int32_t distance_mm);   /* TYPE_MOVE; +forward default            */
MotionParams motion_turn(int32_t degrees);       /* TYPE_TURN in place; +CCW/left default  */

/* no-op params for zero-size motion */
MotionParams motion_none();

/* ---- geometric reference (uses motor_config.h; for calibration; not required at runtime) ---- */
double motion_wheel_circumference_mm();                 /* pi * WHEEL_DIAMETER_MM                 */
double motion_mm_per_wheel_rev_mm();                    /* mm per wheel rev == circumference      */
double motion_mm_per_motor_rev_mm();                    /* circumference / N20_GEAR_RATIO         */
double motion_turn_wheel_arc_mm(int32_t degrees);       /* signed per-wheel arc for in-place turn */

} /* namespace motion */
