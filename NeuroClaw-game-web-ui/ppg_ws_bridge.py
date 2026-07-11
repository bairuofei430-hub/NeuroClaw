import asyncio
import json
import sys

import websockets


CLIENTS = set()


async def handler(websocket):
    CLIENTS.add(websocket)
    try:
        await websocket.wait_closed()
    finally:
        CLIENTS.discard(websocket)


async def broadcast_hr(hr):
    message = json.dumps({"hr": int(round(float(hr)))})
    if CLIENTS:
        await asyncio.gather(*(client.send(message) for client in CLIENTS), return_exceptions=True)


async def stdin_loop():
    print("输入真实心率数字后回车，例如 82。网页会收到 {'hr': 82}。")
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            await asyncio.sleep(0.1)
            continue
        value = line.strip()
        if not value:
            continue
        try:
            await broadcast_hr(float(value))
        except ValueError:
            print(f"忽略非数字输入: {value}")


async def main():
    async with websockets.serve(handler, "127.0.0.1", 8765):
        print("PPG WebSocket bridge: ws://127.0.0.1:8765")
        await stdin_loop()


if __name__ == "__main__":
    asyncio.run(main())
