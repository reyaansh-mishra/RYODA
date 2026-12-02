#include <UART.h>
#include <mic_task.h>
#include <motor.h>

#include "src/Motor/motor_config.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

void app_main(void) {
        uart_init();
        xTaskCreate(mic_task, "mic_task", 4096, NULL, 5, NULL);

        // /* motor: TB6612FNG + two N20 (open-loop); move via motor_run(MESSAGE) -> motor_task */
        // motor_init();        // NO RUNNING MOTOR
        xTaskCreate(motor_task, "motor_task", MOTOR_TASK_STACK, NULL, MOTOR_TASK_PRIORITY, NULL);
};
