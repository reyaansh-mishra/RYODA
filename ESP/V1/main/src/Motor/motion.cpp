/*
 * main/src/Motor/motion.cpp
 * Pure kinematics + trapezoidal profile. No ESP-IDF.
 * By Reyaansh Mishra
 *
 * CALIBRATION (open loop; nothing measured automatically). To hit a reasonable accuracy range
 * on a real robot, measure once and set in motor_config.h:
 *   1. Wheel diameter -> WHEEL_DIAMETER_MM; wheel separation -> TRACK_WIDTH_MM.
 *   2. N20 gear ratio -> N20_GEAR_RATIO (datasheet; plain N20 has no encoder).
 *   3. Cruise speed: at CRUISE_DUTY, measure straight speed -> MOVE_MM_PER_SEC; in-place
 *      angular speed -> TURN_DEG_PER_SEC. (These are what actually scale duration.)
 *   4. Straight test: command a known distance, measure actual -> CAL_MM_SCALE; fix inversion.
 *   5. 360deg in-place test: measure actual -> CAL_TURN_SCALE; effective track width
 *      TRACK_WIDTH_EFF_MM; per-side trim K_LEFT / K_RIGHT / CAL_LEFT_RIGHT_TRIM for straightness.
 *   6. Re-verify across battery voltage (motor speed sags with voltage); stable VM helps.
 * SUCCESS reports profile completion, NOT measured arrival. Error accumulates open-loop.
 */

#include "motion.h"

#include <math.h>

#include "motor_config.h"

namespace motion {

namespace {
inline int sgn(int32_t v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }
inline double iabs_mm(int32_t v) { return (double)(v < 0 ? -(int64_t)v : (int64_t)v); }
inline double clampd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
} /* anonymous namespace */

Trapezoid make_trapezoid(double distance, double v_cruise, double accel) {
        Trapezoid tz{};
        tz.D = fabs(distance);
        tz.V = v_cruise;
        tz.A = accel;

        if (tz.D <= 0.0 || tz.V <= 0.0 || tz.A <= 0.0) {
                tz.Vpeak = 0.0; tz.t_a = 0.0; tz.t_c = 0.0; tz.T = 0.0;
                return tz;
        }

        double t_a = tz.V / tz.A;                 /* time to reach cruise                 */
        double noncruise_dist = (tz.V * tz.V) / tz.A; /* accel+decel distance at full cruise */

        if (tz.D >= noncruise_dist) {
                /* trapezoid: accel + cruise + decel */
                tz.Vpeak = tz.V;
                tz.t_a   = t_a;
                tz.t_c   = (tz.D - noncruise_dist) / tz.V;
        } else {
                /* triangular: never reaches cruise; peak = sqrt(D*A) */
                tz.Vpeak = sqrt(tz.D * tz.A);
                tz.t_a   = tz.Vpeak / tz.A;       /* = sqrt(D/A) */
                tz.t_c   = 0.0;
        }

        tz.T = 2.0 * tz.t_a + tz.t_c;
        return tz;
}

double trapezoid_k(const Trapezoid& tz, double t) {
        if (tz.Vpeak <= 0.0 || tz.T <= 0.0) return 0.0;
        if (t <= 0.0) return 0.0;
        if (t >= tz.T) return 0.0;

        double speed;
        double t_d_start = tz.t_a + tz.t_c;       /* start of decel */

        if (t < tz.t_a) {
                speed = tz.A * t;                 /* accelerate     */
        } else if (t < t_d_start) {
                speed = tz.Vpeak;                 /* cruise         */
        } else {
                speed = tz.Vpeak - tz.A * (t - t_d_start);  /* decelerate */
        }

        return clampd(speed / tz.Vpeak, 0.0, 1.0);
}

MotionParams motion_move(int32_t distance_mm) {
        MotionParams p{};
        int s = sgn(distance_mm);

        /* +distance = forward by default; MOTOR_MOVE_INVERT flips both wheels */
        int dir = s;
#if MOTOR_MOVE_INVERT
        dir = -dir;
#endif
        /* CAL_MM_SCALE corrects systematic distance error; magnitude only */
        p.distance  = iabs_mm(distance_mm) * (double)CAL_MM_SCALE;
        p.v_cruise  = (double)MOVE_MM_PER_SEC;
        if (p.v_cruise > (double)MOTION_MAX_SPEED_MM_S) p.v_cruise = (double)MOTION_MAX_SPEED_MM_S;
        p.accel     = (double)MOTION_ACCEL_MM_S2;
        p.dir_left  = dir;
        p.dir_right = dir;
        return p;
}

MotionParams motion_turn(int32_t degrees) {
        MotionParams p{};
        int s = sgn(degrees);

        /* +degrees = CCW/left in place by default: left wheel back, right wheel forward */
        int sL = -s;
        int sR = +s;
#if MOTOR_TURN_INVERT
        sL = -sL; sR = -sR;
#endif
        /* CAL_TURN_SCALE corrects systematic angle error; magnitude only */
        p.distance  = iabs_mm(degrees) * (double)CAL_TURN_SCALE;
        p.v_cruise  = (double)TURN_DEG_PER_SEC;
        if (p.v_cruise > (double)MOTION_MAX_TURN_DEG_S) p.v_cruise = (double)MOTION_MAX_TURN_DEG_S;
        p.accel     = (double)MOTION_ACCEL_DEG_S2;
        p.dir_left  = sL;
        p.dir_right = sR;
        return p;
}

MotionParams motion_none() {
        MotionParams p{};
        p.distance = 0.0; p.v_cruise = 0.0; p.accel = 0.0;
        p.dir_left = 0; p.dir_right = 0;
        return p;
}

double motion_wheel_circumference_mm() { return M_PI * (double)WHEEL_DIAMETER_MM; }
double motion_mm_per_wheel_rev_mm()    { return motion_wheel_circumference_mm(); }
double motion_mm_per_motor_rev_mm()    { return motion_wheel_circumference_mm() / (double)N20_GEAR_RATIO; }

/* in-place turn: each wheel traces arc s = +-phi_rad * W_eff / 2 (mm).
 * +degrees=CCW/left: left wheel sign negative, right wheel sign positive. */
double motion_turn_wheel_arc_mm(int32_t degrees) {
        double phi_rad = ((double)degrees) * (M_PI / 180.0);
        return (phi_rad * (double)TRACK_WIDTH_EFF_MM) / 2.0;   /* magnitude; caller applies sign */
}

} /* namespace motion */
