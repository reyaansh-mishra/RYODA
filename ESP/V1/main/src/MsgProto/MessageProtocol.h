/*
 * main/includes/MessageProtocol.h
 * By Reyaansh Mishra
 */

#pragma once
#include <stdint.h>

typedef int32_t         millimeters_t;
typedef int32_t         degrees_t;
typedef uint32_t        id_t;

enum TYPE : uint8_t {
        TYPE_REPLY   = 0x1,
        TYPE_MOVE    = 0x2,
        TYPE_TURN    = 0x3,
};

static_assert(sizeof(TYPE) == 1);

enum STATUS : uint8_t {
        STATUS_SUCCESS         = 0x1,
        STATUS_ACCEPTED        = 0x2,
        STATUS_FAIL            = 0x3,
        STATUS_NOT_ACCEPTED    = 0x4
};
static_assert(sizeof(STATUS) == 1);

struct MESSAGE {
        /* HEADER */
        enum TYPE       type;
        id_t            id;

        /* BODY/PAYLOAD */
        union {
                millimeters_t   distance;
                degrees_t       degrees;
                enum STATUS     status;
        };
};
