@echo off
setlocal
cd /d "%~dp0\.."

echo Starting TensorBoard...
echo URL: http://localhost:6006/
echo Press Ctrl+C to stop.
python -c "import sys; from tensorboard.main import run_main; sys.argv[0] = 'tensorboard'; sys.exit(run_main())" --logdir artifacts/logs/sac --bind_all
