import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
#basic information
df=pd.read_csv(r"C:\Users\DELL\Desktop\train_u6lujuX_CVtuZ9i (1).csv")
p=pd.DataFrame(df)
#visualization
'''plt.figure(figsize=(6,4))
df["Loan_Status"].value_counts().plot(kind="bar")
plt.title("loan status count")
plt.show()
num_cols=["ApplicantIncome","CoapplicationIncome","LoanAmount","Loan_Amount_Term"]
for col in num_cols:
    if col in df.columns:
        plt.figure(figsize=(6,4))
        sns.histplot(df[col],bins=30)
        plt.title(f"distribution of {col}")
        plt.show()
#correlation heatmap
plt.figure(figsize=(7,5))
sns.heatmap(df.select_dtypes(include=np.number).corr(),annot=True,cmap="Blues")
plt.title("correlation heatmap")
plt.show()
#preprocessing
df["Loan_Status"]=df["Loan_Status"].map({"Y":1,"N":0})
if "Dependents" in df.columns:
    df["Dependents"]=df["Dependents"].replace("3+",3).astype(float)
#Fill missing numeric values with median
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].median())
# One-hot encode manually (using pandas)
df = pd.get_dummies(df, drop_first=True)'''
# TRAIN-TEST SPLIT (Manual)
def train_test_split_manual(X, y, test_size=0.2):
    n = len(X)
    test_count = int(n * test_size)
    indices = np.random.permutation(n)
    
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

# Separate features and target
X = df.drop("Loan_Status", axis=1).values
y = df["Loan_Status"].values.reshape(-1, 1)

# Normalize features manually
X=df.drop("Loan_Status",axis=1).apply(pd.to_numeric,errors="coerce")
X=X.fillna(0)
X=X.values
y=df["Loan_Status"].values.reshape(-1,1)
X = (X - X.mean(axis=0))/(X.std(axis=0)+1e-8)
X_train, X_test, y_train, y_test = train_test_split_manual(X, y)
# Ensure all columns numeric
df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

# Split X, y
X = df.drop("Loan_Status", axis=1).values.astype(float)
y = df["Loan_Status"].values.reshape(-1, 1).astype(float)

# SAFE normalization
mean = X.mean(axis=0)
std = X.std(axis=0)
std[std == 0] = 1
X = (X - mean) / std

def train_test_split_manual(X, y, test_size=0.2):
    n = len(X)
    indices = np.random.permutation(n)
    split = int(n * (1 - test_size))

    X_train = X[indices[:split]]
    X_test  = X[indices[split:]]

    y_train = y[indices[:split]]
    y_test  = y[indices[split:]]

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = train_test_split_manual(X, y)
'''def train_logistic_regression(X, y, lr=0.01, epochs=3000):
    X = X.astype(float)
    y = y.astype(float)

    m, n = X.shape

    W = np.zeros((n, 1), dtype=float)
    b = 0.0

    for i in range(epochs):
        z = np.dot(X, W) + b
        y_pred = 1 / (1 + np.exp(-z))

        dw = (1/m) * np.dot(X.T, (y_pred - y))
        db = (1/m) * np.sum(y_pred - y)

        W -= lr * dw
        b -= lr * db

        if i % 500 == 0:
            loss = -np.mean(y*np.log(y_pred + 1e-8) + (1-y)*np.log(1-y_pred + 1e-8))
            print(f"Epoch {i}, Loss={loss:.4f}")

    return W, b

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X dtype:", X_train.dtype)
print("y dtype:", y_train.dtype)'''
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logistic_regression(X, y, lr=0.01, epochs=2000):
    m, n = X.shape
    W = np.zeros((n,1))
    b = 0

    for i in range(epochs):
        z = X.dot(W) + b
        y_pred = sigmoid(z)

        # gradients
        dW = (1/m) * X.T.dot(y_pred - y)
        db = (1/m) * np.sum(y_pred - y)

        # update
        W -= lr * dW
        b -= lr * db

        # Optional: print loss
        if i % 500 == 0:
            loss = -np.mean(y*np.log(y_pred+1e-8) + (1-y)*np.log(1-y_pred+1e-8))
            print("Epoch", i, "Loss:", loss)

    return W, b

W, b = train_logistic_regression(X_train, y_train)

def predict(X, W, b):
    return (sigmoid(X.dot(W) + b) >= 0.5).astype(int)

y_pred = predict(X_test, W, b)
accuracy = np.mean(y_pred == y_test)

print("Model Accuracy:", accuracy)



#for accuracy
plt.bar(["Accuracy"], [accuracy])
plt.title("Loan Approval Model Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()
def loan_prediction(new_data_row, W, b):
    new_data_row = (new_data_row - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    pred = sigmoid(new_data_row.dot(W) + b)
    if pred >= 0.5:
        return "Approved"
    else:
        return "Rejected"


