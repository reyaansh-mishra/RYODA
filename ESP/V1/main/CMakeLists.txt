file(GLOB_RECURSE SRCS "src/*.c" "src/*.cpp")
idf_component_register(SRCS ${SRCS}
                       INCLUDE_DIRS "." "includes"
	               PRIV_REQUIRES esp_driver_usb_serial_jtag esp_driver_uart esp_psram esp_driver_i2s esp_driver_ledc esp_driver_gpio esp_timer)
