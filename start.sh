#!/bin/bash
# start.sh — Railway runs this via Procfile
# Trains the model if pkl files are missing, then starts gunicorn.

if [ ! -f model.pkl ]; then
  echo "Training model..."
  python train_model.py
fi

exec gunicorn app:app