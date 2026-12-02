/*
 * main/src/UART.c
 * By Reyaansh Mishra
 */

#include "driver/usb_serial_jtag.h"
#include "esp_psram.h"
#include "freertos/FreeRTOS.h"

#include <UART.h>
#include <stdio.h>

void uart_init(void) {
        usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
        cfg.tx_buffer_size = 8192;
        usb_serial_jtag_driver_install(&cfg);
     
        // give macOS a moment to enumerate the port before we say anything
        vTaskDelay(pdMS_TO_TICKS(2000));
}

// void uart_start_streaming() {
//         char line[256];
//         size_t len = 0;
//         uint8_t c;
//         while (1) {
//                 if (usb_serial_jtag_read_bytes(&c, 1, portMAX_DELAY) <= 0) continue;
//                 if (c == '\n' || c == '\r') {          // accept either terminator
//                         if (len) {
//                                 line[len] = '\0';
//                                 usb_serial_jtag_write_bytes(line, len, pdMS_TO_TICKS(100));
//                                 usb_serial_jtag_write_bytes("\r\n", 2, pdMS_TO_TICKS(100));
//                                 len = 0;
//                         }
//                 } else if (len < sizeof(line) - 1) {
//                         line[len++] = c;
//                 }
//         }
// };
