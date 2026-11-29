/*
 * main/includes/MessageProtocol.h
 * By Reyaansh Mishra
 */

#pragma once

#include <stdint.h>

void encode(const struct MESSAGE* msg, uint8_t* buffer);
struct MESSAGE decode (uint8_t* src);
