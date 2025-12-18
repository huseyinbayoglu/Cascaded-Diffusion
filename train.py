import argparse
from loguru import logger
from src.config import Config
from src.builder import build_trainer

def main():
    # 1. Parse CLI Arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()

    # 2. Load Config
    logger.info(f"🚀 Loading configuration from {args.config}...")
    cfg = Config.load(args.config)
    
    logger.info(f"🎯 Training Stage: {cfg.data.stage.upper()}")

    # 3. Build Everything
    trainer = build_trainer(cfg)

    # 4. Start Training
    logger.info("🔥 Starting training...")
    trainer.train()

if __name__ == "__main__":
    main()