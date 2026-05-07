.PHONY: install check-gpu lab lint format test python visualize-data train validate predict train-geotrunet validate-geotrunet predict-geotrunet train-betavae eval-betavae

install:
	poetry install --with dev --no-root

check-gpu:
	poetry run python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('device_count', torch.cuda.device_count()); print('device_name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

lab:
	poetry run jupyter lab --ip=0.0.0.0 --no-browser --allow-root

lint:
	poetry run ruff check src scripts

lint-all:
	poetry run ruff check .

format:
	poetry run ruff format src scripts tests

format-all:
	poetry run ruff format .

test:
	poetry run pytest

python:
	poetry run python

visualize-data:
	poetry run python scripts/visualize_data_overview.py

train:
	poetry run python scripts/train_wgangp.py --config configs/wgangp_v1.yaml

validate:
	poetry run python scripts/validate_checkpoint.py --config configs/wgangp_v1.yaml --checkpoint saved_models/wgangp_v1/best_jja_rmse.pt

predict:
	poetry run python scripts/predict_jja2003.py --config configs/wgangp_v1.yaml --checkpoint saved_models/wgangp_v1/best_jja_rmse.pt

train-geotrunet:
	poetry run python scripts/train_wgangp.py --config configs/geotrunet_v1_t8_metonly.yaml

validate-geotrunet:
	poetry run python scripts/validate_checkpoint.py --config configs/geotrunet_v1_t8_metonly.yaml --checkpoint saved_models/geotrunet_v1_t8_metonly/best_jja_rmse.pt

predict-geotrunet:
	poetry run python scripts/predict_jja2003.py --config configs/geotrunet_v1_t8_metonly.yaml --checkpoint saved_models/geotrunet_v1_t8_metonly/best_jja_rmse.pt

train-betavae:
	poetry run python scripts/train_hr_rain_beta_vae.py --config configs/ae_hr_rain_det.yaml

eval-betavae:
	poetry run python scripts/eval_hr_rain_autoencoder.py --config configs/ae_hr_rain_det.yaml --checkpoint saved_models/ae_hr_rain_det/best_jja_rmse.pt
