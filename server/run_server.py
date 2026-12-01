import uvicorn
from config import ServerConfig
import os
from runtime import data_path

if __name__ == "__main__":
    os.makedirs(data_path("output"), exist_ok=True)
    config = ServerConfig.load_or_default()
    uvicorn.run("main:app", host=config.host, port=config.port, reload=False)
