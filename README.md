# Used Car Price Prediction

[Русская версия](README.ru.md)

A tabular regression project comparing a median-price baseline, Ridge regression, and CatBoost to estimate used car listing prices. The project covers data quality checks, model evaluation, error analysis by price segment, CSV predictions, and a FastAPI service packaged with Docker. Automated tests and Ruff checks run through GitHub Actions.

**Main result:** CatBoost achieved a test MAE of **RUB 183,696**, approximately **20.5% lower than Ridge**.

## Dataset

Source: [Used Cars on Hugging Face](https://huggingface.co/datasets/imbalet/used_cars).

The dataset used in this experiment contains **432,227 rows and 21 columns** and covers the Russian car market. The target is `price`, measured in Russian rubles (RUB). Features include make, model, production year, mileage, region, ownership count, engine specifications, transmission, drive type, trim level, and generation information.

Download `dataset.csv` from the source and save it as **`cars.csv` in the project root**. The download is not performed automatically. Some categorical values, such as Russian region names, remain in their original language.

## Project Files

```text
.github/workflows/ci.yml   # GitHub Actions: Ruff and API tests
.dockerignore             # Exclusions from the Docker build context
.gitignore                # Exclusions from Git tracking
Dockerfile                # API image definition
README.md                 # English documentation
README.ru.md              # Russian documentation
app.py                    # FastAPI application and model loading
experiment.ipynb          # Data exploration, training, and evaluation
predict.py                # CSV prediction command
requirements.txt          # Notebook and training dependencies
requirements-api.txt      # API runtime dependencies
requirements-dev.txt      # API dependencies plus pytest, httpx2, and Ruff
sample_request.json       # Sample API request used by the tests
test_app.py               # API tests
```

The repository also contains `dataset.zip`. Alternatively, obtain the data from the source linked above. The notebook expects the extracted dataset to be named `cars.csv` in the project root.

Model artifacts are distributed separately in the [model-v1 release](https://github.com/it-almost-worked/predict_car_price/releases/tag/model-v1):

```text
models/
├── catboost.cbm
└── metadata.json
```

Running the notebook can also generate these artifacts and `cars_example.csv`. The CSV prediction command generates `predictions.csv`.

## Installation

Use **Python 3.13** for the documented setup. The training notebook records Python 3.13.5, and the Docker image uses Python 3.13.

```bash
git clone https://github.com/it-almost-worked/predict_car_price.git
cd predict_car_price
```

Repository access is required if the project is private. Optionally create and activate an isolated environment on macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies for the task you want to perform:

| Task | Command |
|---|---|
| Notebook and model training | `python -m pip install -r requirements.txt` |
| API or CSV predictions | `python -m pip install -r requirements-api.txt` |
| API development, tests, and Ruff | `python -m pip install -r requirements-dev.txt` |

`requirements-dev.txt` includes `requirements-api.txt`. The notebook dependencies are separate; install them as well if you plan to train models. The files pin direct dependency versions, not every transitive dependency.

## Download the Trained Model

Retraining is not required to run the API or prediction command.

1. Open the [model-v1 release](https://github.com/it-almost-worked/predict_car_price/releases/tag/model-v1).
2. Download **both** `catboost.cbm` and `metadata.json` from Assets.
3. Create a `models` directory in the project root and place both files there. Keep the model and metadata from the same release together.

The application resolves this directory relative to `app.py`; the CSV command resolves it relative to `predict.py`. Model files are excluded from Git by `.gitignore`, but included in the Docker image during the build.

If GitHub CLI is installed and authenticated for the repository, the equivalent download is:

```bash
mkdir -p models
gh release download model-v1 --repo it-almost-worked/predict_car_price --pattern catboost.cbm --pattern metadata.json --dir models
```

Download into an empty model directory; the command does not overwrite existing files by default.

## Train and Evaluate

1. Save the dataset as `cars.csv` in the project root.
2. Start JupyterLab from the same directory:

   ```bash
   python -m jupyterlab
   ```

3. Open `experiment.ipynb`, select the environment containing the dependencies, and run all cells from top to bottom. Alternatively, run the notebook in VS Code using that environment as the kernel.
4. The final cells save the CatBoost model, feature metadata, and sample input CSV.

Training is implemented in the notebook; a separate training script is not provided.

## Methodology

The data is randomly split into **60% training, 20% validation, and 20% test**, with `random_state=42`.

- **Median baseline:** predicts the training-set median price for every vehicle.
- **Ridge:** numerical median imputation and standardization; categorical imputation with `unknown` and one-hot encoding. Preprocessing and regression are combined in a pipeline fitted on the training set. Model parameters: `alpha=1.0`, `solver="lsqr"`.
- **CatBoost:** missing categorical values are replaced with `unknown` and categories are passed directly to the model. Numerical missing values are handled internally. Parameters: `iterations=1000`, `depth=6`, `learning_rate=0.5`, `loss_function="RMSE"`, and `random_seed=42`. The best iteration is selected using validation MAE, with `early_stopping_rounds=100`.

**MAE** is the mean absolute difference between predicted and observed prices, measured in RUB. Lower is better. The test set is reserved for final evaluation and is not used to select parameters.

No exact duplicate rows were found. Rows with missing feature values were retained; the target had no missing values. Hyperparameter search was not performed.

## Results

| Model | Validation MAE (RUB) | Test MAE (RUB) |
|---|---:|---:|
| Median baseline | 1,049,182 | 1,047,220 |
| Ridge | 228,880 | 230,988 |
| CatBoost | **182,790** | **183,696** |

CatBoost outperformed Ridge in this experiment and was selected for the prediction command. Its best validation result occurred at the final iteration; early stopping was not triggered.

### Validation Errors by Price Segment

Segments are defined using training-set price tertiles, with boundaries of **RUB 739,500** and **RUB 1,676,000**.

| Segment | Vehicles | Baseline MAE (RUB) | Ridge MAE (RUB) | CatBoost MAE (RUB) |
|---|---:|---:|---:|---:|
| Low-price: ≤ 739,500 | 28,837 | 708,497 | 139,269 | **82,843** |
| Mid-price: > 739,500 and ≤ 1,676,000 | 28,641 | 232,227 | 152,258 | **135,881** |
| High-price: > 1,676,000 | 28,967 | 2,196,098 | 393,848 | **328,669** |

CatBoost achieved lower MAE in every segment. Higher absolute errors for expensive vehicles do not, by themselves, establish higher relative errors.

## Predict from a CSV File

After downloading the model or exporting it from the notebook, execute from the project root:

```bash
python predict.py --input new_cars.csv --output predictions.csv
```

The notebook also generates a small sample CSV:

```bash
python predict.py --input cars_example.csv --output predictions.csv
```

A `models` directory containing `catboost.cbm` and `metadata.json` must be located next to the script. The model directory is resolved relative to `predict.py`; input and output paths are resolved relative to the terminal's current directory unless absolute paths are supplied.

### Input Schema

Each row represents a vehicle. The CSV must contain all 20 training features:

```text
owners, year, region, mileage, mark, model, complectation,
steering_wheel, gear_type, engine, transmission, power,
displacement, characteristics, color, body_type_type,
body_type_name, super_gen_name, super_gen_year_from, super_gen_year_to
```

Use the same units and categorical conventions as the source dataset. Numerical columns must contain numbers or missing values. The `price` column is optional and is not used for prediction. The script checks for missing columns, selects features in the saved order, and applies categorical preprocessing.

### Output

The output CSV retains the input columns and adds **`predicted_price`**, measured in RUB. An existing column with that name is replaced. An existing output file at the supplied path is overwritten.

The notebook includes an optional check comparing script predictions against in-memory predictions for the ten sample vehicles. Run it only after the prediction command has created the output CSV.

## Run the API Locally

Install `requirements-api.txt` and download the two model artifacts first. From the project root, run:

```bash
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8001
```

Keep the terminal open. Wait for `Application startup complete`, then visit:

- [Health check](http://127.0.0.1:8001/health)
- [Interactive API documentation](http://127.0.0.1:8001/docs)

Stop the server with **Ctrl+C**. `--reload` is intended for local development.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Report application status and whether the model is loaded |
| POST | `/predict` | Accept one vehicle as a JSON object and return its estimated price |

Successful health response:

```json
{"status": "ok", "model_loaded": true}
```

Send the checked-in sample request from another terminal:

```bash
curl --fail-with-body -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" --data-binary @sample_request.json
```

Example response structure; the price depends on the input vehicle:

```json
{"predicted_price": 1025789.46, "currency": "RUB"}
```

In the interactive documentation, expand **POST /predict → Try it out**, paste the contents of `sample_request.json`, and select **Execute**.

### Validation and Preprocessing

Pydantic validates the input before prediction. Required fields must be provided; `mark`, `model`, and `region` must be nonempty; `owners` must be at least 1; `mileage` must be nonnegative; `power` must be positive; and year fields must be at least 1900. Invalid requests return **HTTP 422** with field-level details.

The fields `complectation`, `super_gen_name`, `displacement`, and `super_gen_year_to` may be omitted or set to `null`. A supplied displacement must be positive. The other fields are required. The API accepts a single object, not a JSON array, and does not require `price`.

At startup, `lifespan` loads the model and metadata once via `asyncio.to_thread` and stores them in `app.state`. Startup fails if the artifacts cannot be loaded. For each request, feature order comes from the metadata, categorical missing values become `unknown`, categories become strings, and numerical missing values become `NaN` before prediction.

## Run with Docker

Start Docker Desktop (macOS/Windows) or Docker Engine (Linux). Download both model files into `models/` **before building**; the Dockerfile copies them into the image. No dataset is required to serve predictions.

From the project root:

```bash
docker build -t car-price-api .
docker run --rm -p 127.0.0.1:8002:8000 car-price-api
```

The image contains Python 3.13, the API dependencies, the OpenMP runtime `libgomp1`, application code, and the two model artifacts. The server listens on port 8000 inside the container; port 8002 is exposed locally on the host.

- [Container health check](http://127.0.0.1:8002/health)
- [Container API documentation](http://127.0.0.1:8002/docs)

To send a request, use the same curl command as above with port **8002**. Stop the foreground container with **Ctrl+C**. `--rm` removes the stopped container, while the image remains available. Rebuild the image after changing application code, dependencies, or model artifacts.

`.dockerignore` excludes local datasets, notebooks, environments, and caches from the build context. It deliberately does not exclude `models/`.

## Tests and Code Checks

Install development dependencies and download the model artifacts:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest test_app.py -v
python -m ruff check --select E4,E7,E9,F,I,ASYNC,PIE app.py predict.py test_app.py
```

The tests cover:

- application startup, model loading, and the `/health` response;
- a valid prediction request returning a finite numeric price and RUB currency;
- rejection of negative mileage with HTTP 422 and an error for that field.

`sample_request.json` supplies the test input. `TestClient` starts the application's lifespan, so the real model files are required; a separately running Uvicorn server is not required. These tests check API behavior, not predictive accuracy, which is evaluated in the notebook.

## GitHub Actions

[API checks](https://github.com/it-almost-worked/predict_car_price/actions/workflows/ci.yml) is defined in `.github/workflows/ci.yml` and runs on pushes, pull requests, or manual dispatch.

The workflow prepares Python 3.13 on Ubuntu, installs system and development dependencies, runs Ruff, downloads `catboost.cbm` and `metadata.json` from release `model-v1`, and runs the API tests. It uses GitHub's automatic token with read-only repository content permissions to access release assets, including those in the private repository; no personal access token needs to be added for this workflow.

The workflow checks code and tests. It does not retrain the model, build the Docker image, or deploy a service. A successful Actions run and a local Docker build/prediction were verified during development.

## Limitations

- Prices are listing prices, not verified final transaction prices.
- The collection date is insufficiently documented; this experiment does not establish accuracy for current market prices.
- Random splitting does not evaluate future-price performance. No temporal split was performed.
- Exact duplicate checks do not rule out repeated listings with modified attributes.
- These results compare specific configurations, without hyperparameter search; they do not prove universal superiority of one algorithm.
- Direct dependency versions are pinned. The API tests passed in GitHub Actions and the Docker image was built and run locally; complete model retraining in a clean environment was not verified.
- The service is intended for local use and does not implement authentication or rate limiting.

This is an educational price-estimation project rather than a deployed valuation service.
