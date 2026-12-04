/*
 * main/src/MessageProtocol.cpp
 * By Reyaansh Mishra
 */

#include <cstdint>
extern "C" {
        #include "MessageProtocol.h"
}
#include <string.h>

extern "C" void encode(const struct MESSAGE* msg, uint8_t* buffer)
{
        buffer[0] = static_cast<uint8_t>(msg->type);

        buffer[1] = (msg->id >> 0)  & 0xFF;
        buffer[2] = (msg->id >> 8)  & 0xFF;
        buffer[3] = (msg->id >> 16) & 0xFF;
        buffer[4] = (msg->id >> 24) & 0xFF;

        int32_t payload = 0;

        switch (msg->type) {
                case TYPE_MOVE:
                        payload = (uint32_t)msg->distance;
                        break;

                case TYPE_TURN:
                        payload = (uint32_t)msg->degrees;
                        break;

                case TYPE_REPLY:
                        payload = (uint32_t)(msg->status);
                        break;
                
                case DONOT_SEND:
                case SEND:
                        payload = (uint32_t)0;
                        break;
                
        }

        uint32_t raw = static_cast<uint32_t>(payload);

        buffer[5] = (raw >> 0)  & 0xFF;
        buffer[6] = (raw >> 8)  & 0xFF;
        buffer[7] = (raw >> 16) & 0xFF;
        buffer[8] = (raw >> 24) & 0xFF;
}

extern "C" struct MESSAGE decode (const uint8_t* src) {
        struct MESSAGE msg{};

        msg.type        = static_cast<enum TYPE>(src[0]);
        msg.id          = ((uint32_t)src[1])       |
                        ((uint32_t)src[2] << 8)  |
                        ((uint32_t)src[3] << 16) |
                        ((uint32_t)src[4] << 24);
        
        switch (msg.type) {
                case TYPE_REPLY:
                        /* payload is a 4-byte LE value; cast into the 1-byte STATUS enum.
                         * (was memcpy(&msg.status,&src[5],4): 4-byte copy into a 1-byte field.) */
                        msg.status = static_cast<enum STATUS>(
                                ((uint32_t)src[5])       |
                                ((uint32_t)src[6] << 8)  |
                                ((uint32_t)src[7] << 16) |
                                ((uint32_t)src[8] << 24));
                        break;
                case TYPE_MOVE:
                        memcpy(&msg.distance, &src[5], 4);
                        break;
                case TYPE_TURN:
                        memcpy(&msg.degrees, &src[5], 4);
                        break;
                case DONOT_SEND:
                case SEND:
                        break;
        };

        return msg;
};
