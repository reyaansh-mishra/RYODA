/*
 * main/src/mic_test.c
 *
 * Real INMP441 I2S MEMS microphone source.
 * Drop-in replacement for fake_mic_task.c: NO fake/synthetic audio.
 * Samples are read from the INMP441 over I2S and streamed out, unchanged
 * in shape, exactly like fake_mic_task.c did with its 440 Hz sine.
 *
 * ----------------------------------------------------------------------
 * Hardware wiring (INMP441 -> ESP32-S3):
 *   VDD -> 3V3                 (3.3 V ONLY, never 5 V)
 *   GND -> GND                 (common ground)
 *   SCK -> MIC_PIN_SCK         (I2S bit clock / BCLK, ESP32 outputs)
 *   WS  -> MIC_PIN_WS          (I2S word select / LRCLK, ESP32 outputs)
 *   SD  -> MIC_PIN_SD          (I2S serial data out, ESP32 input)
 *   L/R -> GND                 (LEFT slot; match MIC_SLOT; not an ESP32 pin)
 * No MCLK is needed. INMP441 is an I2S (Philips) 24-bit-in-32-bit-slot mic.
 * ----------------------------------------------------------------------
 *
 * Output contract (UNCHANGED from fake_mic_task.c, so the host sees
 * nothing different except sine -> real audio):
 *   USB-Serial-JTAG, 16 kHz mono 16-bit PCM, 320-sample (640-byte) frames,
 *   20 ms/frame, header [0xAA, 0x01, seq, len_lo, len_hi], PCM little-endian.
 * ----------------------------------------------------------------------
 */

#include <stdint.h>

#include "driver/i2s_std.h"
#include "driver/usb_serial_jtag.h"
#include "esp_err.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/projdefs.h"
#include "freertos/task.h"

#include <MessageProtocol.h>

#include <mic_task.h>

/* ============================ PIN WIRING ============================ */
/* Placeholders for now. Set each to a free GPIO on your ESP32-S3.
 * Avoid strapping pins (0,3,45,46), USB (19,20), UART0 (43,44),
 * flash (26-32) and PSRAM (33-37). Safe examples: 4, 5, 6. */
#define MIC_I2S_PORT    I2S_NUM_0          /* I2S peripheral; S3 has I2S_NUM_0/I2S_NUM_1 */
#define MIC_PIN_SCK     5                  /* INMP441 SCK -> ESP32 GPIO */
#define MIC_PIN_WS      15                 /* INMP441 WS  -> ESP32 GPIO */
#define MIC_PIN_SD      18                 /* INMP441 SD  -> ESP32 GPIO */
/* INMP441 L/R -> GND (LEFT slot); not an ESP32 GPIO. */
#define MIC_SLOT        I2S_STD_SLOT_LEFT  /* L/R=GND -> left slot                     */
/* =================================================================== */

/* Audio params identical to fake_mic_task.c. */
#define SAMPLE_RATE   16000
#define FRAME_SAMPLES 320                  /* 20 ms, 640 bytes */
#define FRAME_BYTES   (FRAME_SAMPLES * 2)
#define SYNC          0xAA
#define T_AUDIO       0x01

/* INMP441 outputs 24-bit samples MSB-first in 32-bit slots (low byte 0).
 * We read 32-bit slots and keep the top 16 bits for 16-bit PCM output.
 * MIC_SHIFT adds an extra right-shift (digital attenuation) if you want
 * headroom; 0 keeps full sensitivity. */
#define MIC_SHIFT     0

/* Optional diagnostics to the CONSOLE (UART0), NOT the USB-JTAG audio
 * stream. 0 = silent; 1 = periodic peak level + short-write counts. */
#define MIC_LOG_LEVELS 1

static const char *TAG = "\nmic_test";

/* Convert one INMP441 32-bit slot sample to clamped 16-bit PCM. */
static inline int16_t mic_to_s16(int32_t raw) {
        int32_t s = raw >> (16 + MIC_SHIFT);   /* 24-bit MSB-aligned -> top 16 bits */
        if (s > 32767)  return 32767;
        if (s < -32768) return -32768;
        return (int16_t)s;
}

void mic_task(void *arg) {
        (void)arg;

        static int16_t  pcm[FRAME_SAMPLES];
        static int32_t  raw[FRAME_SAMPLES];
        uint8_t         hdr[5];
        uint8_t         seq                     = 0;
        uint32_t        sent                    = 0;
        uint32_t        short_writes            = 0;
        /* control-message reassembly buffer (9-byte `encode`d frames) */
        uint8_t         ctrl_rx[MESSAGE_ENCODED_SIZE];
        size_t          ctrl_rx_len             = 0;

        bool            donot_send_mic          = false;

        /* ---- I2S RX-only channel, ESP32 is master, INMP441 is slave ---- */
        i2s_chan_handle_t rx_handle = NULL;
        i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(MIC_I2S_PORT, I2S_ROLE_MASTER);

        esp_err_t err = i2s_new_channel(&chan_cfg, NULL, &rx_handle);   /* TX unused */
        if (err != ESP_OK) {
                ESP_LOGE(TAG, "i2s_new_channel failed: %s", esp_err_to_name(err));
                vTaskDelete(NULL);
                return;
        }

        i2s_std_config_t std_cfg = {
                .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),     /* MCLK unused by INMP441 */
                .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT,
                                                                I2S_SLOT_MODE_MONO),
                .gpio_cfg = {
                        .mclk = I2S_GPIO_UNUSED,
                        .bclk = MIC_PIN_SCK,
                        .ws   = MIC_PIN_WS,
                        .dout = I2S_GPIO_UNUSED,
                        .din  = MIC_PIN_SD,
                        .invert_flags = {
                                .mclk_inv = false,
                                .bclk_inv = false,
                                .ws_inv   = false,
                        },
                },
        };
        /* INMP441 L/R tied to GND -> data on LEFT slot. */
        std_cfg.slot_cfg.slot_mask = MIC_SLOT;

        err = i2s_channel_init_std_mode(rx_handle, &std_cfg);
        if (err != ESP_OK) {
                ESP_LOGE(TAG, "i2s_channel_init_std_mode failed: %s", esp_err_to_name(err));
                i2s_del_channel(rx_handle);
                vTaskDelete(NULL);
                return;
        }

        err = i2s_channel_enable(rx_handle);
        if (err != ESP_OK) {
                ESP_LOGE(TAG, "i2s_channel_enable failed: %s", esp_err_to_name(err));
                i2s_del_channel(rx_handle);
                vTaskDelete(NULL);
                return;
        }

        ESP_LOGI(TAG, "INMP441 I2S RX up: %d Hz, %d-sample frames, SCK=%d WS=%d SD=%d slot=LEFT",
                 SAMPLE_RATE, FRAME_SAMPLES, MIC_PIN_SCK, MIC_PIN_WS, MIC_PIN_SD);

        /* Real-time pacing comes from the mic/ESP32 master clock: blocking
         * read of FRAME_SAMPLES returns every ~20 ms. No synthetic timing. */
        while (1) {
                /* poll for control msgs, never block the audio path.
                 * Control msgs are 9-byte `encode`d `struct MESSAGE` frames
                 * (NOT raw sizeof(struct MESSAGE)=12); accumulate across
                 * non-blocking reads so a split read can't drop a message. */
                int r;
                while (ctrl_rx_len < MESSAGE_ENCODED_SIZE &&
                       (r = usb_serial_jtag_read_bytes(ctrl_rx + ctrl_rx_len,
                                                       MESSAGE_ENCODED_SIZE - ctrl_rx_len, 0)) > 0) {
                        ctrl_rx_len += (size_t)r;
                }
                if (ctrl_rx_len == MESSAGE_ENCODED_SIZE) {
                        enum TYPE type = decode(ctrl_rx).type;
                        if (type == DONOT_SEND)
                                donot_send_mic = true;
                        else if (type == SEND)
                                donot_send_mic = false;
                        ctrl_rx_len = 0;
                }

                size_t got = 0;
                err = i2s_channel_read(rx_handle, raw, sizeof(raw), &got, portMAX_DELAY);
                if (err != ESP_OK) {
                        ESP_LOGW(TAG, "i2s_channel_read: %s", esp_err_to_name(err));
                        continue;
                }

                if (donot_send_mic)
                        continue;       /* keep draining I2S so DMA doesn't go stale, just don't ship it */

                int n = (int)(got / sizeof(int32_t));
                if (n > FRAME_SAMPLES) n = FRAME_SAMPLES;

                int peak = 0;
                for (int i = 0; i < n; i++) {
                        int16_t s = mic_to_s16(raw[i]);
                        pcm[i] = s;
                        int a = s < 0 ? -(int)s : (int)s;
                        if (a > peak) peak = a;
                }
                /* On a short read, pad the rest of the frame with silence. */
                for (int i = n; i < FRAME_SAMPLES; i++) pcm[i] = 0;

                hdr[0] = SYNC;
                hdr[1] = T_AUDIO;
                hdr[2] = seq++;
                hdr[3] = FRAME_BYTES & 0xFF;
                hdr[4] = FRAME_BYTES >> 8;

                int a = usb_serial_jtag_write_bytes(hdr, sizeof(hdr), pdMS_TO_TICKS(50));
                int b = usb_serial_jtag_write_bytes(pcm, FRAME_BYTES, pdMS_TO_TICKS(50));
                if (a != sizeof(hdr) || b != FRAME_BYTES) short_writes++;

                sent++;
#if MIC_LOG_LEVELS
                if (sent % 50 == 0)
                        ESP_LOGI(TAG, "frames=%u short_writes=%u peak=%d",
                                 (unsigned)sent, (unsigned)short_writes, peak);
#else
                (void)peak;
#endif
        }
}
