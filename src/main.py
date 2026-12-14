
# Import bibliotek
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Ustalenie głównego katalogu projektu
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Wczytanie konfiguracji z pliku .env
load_dotenv(PROJECT_ROOT / ".env")

# Pobranie parametrów konfiguracyjnych
DATA_PATH = os.getenv("DATA_PATH") or "data/iris.csv"
TEST_SIZE = float(os.getenv("TEST_SIZE") or "0.2")
RANDOM_SEED = int(os.getenv("RANDOM_SEED") or "42")

# Sprawdzenie poprawności wielkości zbioru testowego
if not 0 < TEST_SIZE < 1:
    raise ValueError("TEST_SIZE musi być większe od 0 i mniejsze od 1.")

# Przygotowanie ścieżki do pliku danych
data_path = Path(DATA_PATH)

if not data_path.is_absolute():
    data_path = PROJECT_ROOT / data_path


# Wczytanie gotowego zbioru Iris z biblioteki scikit-learn
iris = load_iris()

# Jeżeli plik CSV jeszcze nie istnieje, tworzymy go
if not data_path.exists():
    data_path.parent.mkdir(parents=True, exist_ok=True)

    iris_df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )

    iris_df["target"] = iris.target

    iris_df.to_csv(data_path, index=False)

    print("Utworzono plik danych:", data_path)


# Wczytanie danych z pliku CSV
df = pd.read_csv(data_path)


# Zadanie 3 - eksploracja danych

print("\nPIERWSZE 5 WIERSZY:")
print(df.head())

print("\nROZMIAR ZBIORU DANYCH:")
print(df.shape)

print("\nSTATYSTYKI OPISOWE:")
print(df.describe())


# Zadanie 4 - podział danych i trenowanie modelu

# Przygotowanie cech (X) i etykiet (y)
X = df.drop("target", axis=1)
y = df["target"]

# Podział danych na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y
)

print("\nPODZIAŁ DANYCH:")
print("Dane treningowe:", X_train.shape)
print("Dane testowe:", X_test.shape)

# Utworzenie regresji logistycznej
model = LogisticRegression(
    max_iter=200,
    random_state=RANDOM_SEED
)

model.fit(X_train, y_train)

# Przewidywanie gatunków kwiatów na danych testowych
y_pred = model.predict(X_test)

# Obliczenie dokładności modelu
accuracy = accuracy_score(y_test, y_pred)

# Utworzenie szczegółowego raportu klasyfikacji
report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
)

# Przygotowanie tekstu z wynikami
results = (
    "OCENA MODELU REGRESJI LOGISTYCZNEJ\n\n"
    f"Accuracy: {accuracy:.4f}\n\n"
    "Classification report:\n"
    f"{report}"
)

# Wyświetlenie wyników w terminalu
print("\nWYNIKI OCENY MODELU:")
print(results)

# Zapis wyników do pliku wyniki.txt
results_path = PROJECT_ROOT / "wyniki.txt"

with open(results_path, "w", encoding="utf-8") as file:
    file.write(results)

print("\nWyniki zapisano w pliku wyniki.txt")


# Informacja o wykorzystanej konfiguracji
print("\nKONFIGURACJA:")
print("Ścieżka do danych:", data_path)
print("Wielkość zbioru testowego:", TEST_SIZE)
print("Ziarno losowości:", RANDOM_SEED)
