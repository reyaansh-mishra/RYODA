/*
 * main/includes/MessageProtocol.h
 * By Reyaansh Mishra
 *
 * Single entry point for the message protocol.
 * Pulls in the canonical protocol types from src/MsgProto/MessageProtocol.h and
 * declares encode()/decode(). C++-ONLY: the canonical header uses C++ fixed-underlying-type
 * enums (enum TYPE : uint8_t); do not include this from C.
 */

#pragma once

#include <stdint.h>

#include "src/MsgProto/MessageProtocol.h"   /* canonical TYPE/STATUS/MESSAGE/millimeters_t/degrees_t/id_t */

#ifdef __cplusplus
extern "C" {
#endif

/* Wire format (see MessageProtocol.cpp): fixed 9-byte little-endian frame. */
#define MESSAGE_WIRE_SIZE 9u

void encode(const struct MESSAGE* msg, uint8_t* buffer);
struct MESSAGE decode(const uint8_t* src);

#ifdef __cplusplus
} /* extern "C" */
#endif
