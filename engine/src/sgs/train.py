"""Entry point shared by local training and the existing job controller."""
from . import enable_model


def main():
    enable_model()
    from sgs_rl.train import main as run
    run()


if __name__ == "__main__":
    main()
