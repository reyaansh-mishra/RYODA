#include <math.h>
#include "driver/usb_serial_jtag.h"
#include "freertos/FreeRTOS.h"
#include "esp_log.h"

/* mic_task.h intentionally NOT included here; the real `mic_task` is
 * provided by main/src/mic_test.c. Old fake-audio code below is kept
 * for reference but compiled out (NOT deleted). */

#define SAMPLE_RATE   16000
#define FRAME_SAMPLES 320                    // 20 ms, 640 bytes
#define FRAME_BYTES   (FRAME_SAMPLES * 2)
#define SYNC          0xAA
#define T_AUDIO       0x01
#define FRAME_PERIOD_MS ((FRAME_SAMPLES * 1000) / SAMPLE_RATE)

/* ---- fake audio source: DISABLED, kept for reference only ---- */
#if 0
void mic_task(void *arg) {
        static int16_t pcm[FRAME_SAMPLES];
        uint32_t sent = 0, short_writes = 0;
        uint8_t hdr[5];
        uint8_t seq = 0;
        float phase = 0.0f;
        const float step = 2.0f * M_PI * 440.0f / SAMPLE_RATE;
        TickType_t next = xTaskGetTickCount();

        while (1) {
                for (int i = 0; i < FRAME_SAMPLES; i++) {
                pcm[i] = (int16_t)(sinf(phase) * 8000.0f);   // ~25% volume
                phase += step;
                if (phase > 2.0f * M_PI) phase -= 2.0f * M_PI;
                }
                hdr[0] = SYNC;
                hdr[1] = T_AUDIO;
                hdr[2] = seq++;
                hdr[3] = FRAME_BYTES & 0xFF;
                hdr[4] = FRAME_BYTES >> 8;

                int a = usb_serial_jtag_write_bytes(hdr, sizeof(hdr), pdMS_TO_TICKS(50));
                int b = usb_serial_jtag_write_bytes(pcm, FRAME_BYTES, pdMS_TO_TICKS(50));
                if (a != sizeof(hdr) || b != FRAME_BYTES) short_writes++;
                if (++sent % 50 == 0)
                // ESP_LOGI("mic", "frames=%u short_writes=%u", (unsigned)sent, (unsigned)short_writes);

                if (xTaskDelayUntil(&next, pdMS_TO_TICKS(FRAME_PERIOD_MS)) == pdFALSE) {
                        next = xTaskGetTickCount();   // we were late: don't try to catch up
                }       // real-time pacing
        }

        // static uint8_t buf[1024];
        // uint8_t n = 0;
        // while (1) {
        //         for (int i = 0; i < sizeof(buf); i++) buf[i] = n++;
        //         usb_serial_jtag_write_bytes(buf, sizeof(buf), pdMS_TO_TICKS(100));
        // }
}
#endif  /* 0 -- fake audio source disabled; see mic_test.c */
