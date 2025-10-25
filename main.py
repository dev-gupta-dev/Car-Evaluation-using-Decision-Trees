import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Sample dataset (you can replace with full CSV)
data = {
    "buying": ["vhigh","vhigh","low","med","high","low","med","high"],
    "maint": ["vhigh","low","low","med","high","low","med","high"],
    "doors": ["2","4","3","4","2","5more","3","4"],
    "persons": ["2","4","4","more","2","more","2","4"],
    "lug_boot": ["small","big","med","big","small","big","small","med"],
    "safety": ["low","high","med","high","low","high","low","med"],
    "class": ["unacc","acc","good","vgood","unacc","acc","unacc","good"]
}
df = pd.DataFrame(data)
print("📂 Car Dataset:\n", df)

encoder = LabelEncoder()
for col in df.columns:
    df[col] = encoder.fit_transform(df[col])

X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# Example: buying=low, maint=med, doors=4, persons=more, lug_boot=big, safety=high
new_car = [[encoder.transform(["low"])[0],
            encoder.transform(["med"])[0],
            encoder.transform(["4"])[0],
            encoder.transform(["more"])[0],
            encoder.transform(["big"])[0],
            encoder.transform(["high"])[0]]]

prediction = model.predict(new_car)
print("\n🚘 Predicted Class:", encoder.inverse_transform(prediction)[0])

plt.figure(figsize=(12,6))
plot_tree(model, feature_names=X.columns, class_names=encoder.classes_, filled=True)
plt.show()
