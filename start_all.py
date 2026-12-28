"""
Unified runner for cloud deployments (Render / Railway / Fly.io / VPS):
Runs the FastAPI web app on $PORT AND, when TELEGRAM_BOT_TOKEN is configured,
starts the Telegram polling bot cleanly in the same event loop.
"""
import asyncio
import logging
import os

import uvicorn

from backend.app import app as fastapi_app, db
from backend.bot import build_bot_application

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("start_all")


async def main() -> None:
    port = int(os.getenv("PORT", "8765"))
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

    config = uvicorn.Config(fastapi_app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)

    if not token:
        logger.warning("TELEGRAM_BOT_TOKEN not set — running web server only on port %s.", port)
        await server.serve()
        return

    bot_app = build_bot_application(token, db=db)
    await bot_app.initialize()
    await bot_app.start()
    assert bot_app.updater is not None
    await bot_app.updater.start_polling(drop_pending_updates=True)
    logger.info("Telegram bot polling + FastAPI web server started on port %s.", port)

    try:
        await server.serve()
    finally:
        logger.info("Shutting down Telegram bot...")
        await bot_app.updater.stop()
        await bot_app.stop()
        await bot_app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
