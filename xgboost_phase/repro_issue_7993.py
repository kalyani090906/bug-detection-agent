
import xgboost as xgb
import matplotlib.pyplot as plt

print("XGBoost version:", xgb.__version__)

# Load the original issue's datasets
train_data = xgb.DMatrix("train.txt?format=libsvm")
test_data = xgb.DMatrix("test.txt?format=libsvm")

# Original issue parameters
params = {
    "eta": 1,
    "objective": "reg:squarederror",
    "lambda": 0.0,
    "base_score": 0.0,
    "nthread": 1,
}

model = xgb.train(
    params,
    train_data,
    num_boost_round=1,
    evals=[(test_data, "test")],
)

# Check predictions against actual labels
print("\n=== ACTUAL LABELS AND PREDICTIONS ===")
predictions = model.predict(test_data)
labels = test_data.get_label()

for actual, predicted in zip(labels, predictions):
    print(f"Actual: {actual:.0f}, Predicted: {predicted:.6f}")

# Compare the three model dump formats, using the feature map
for dump_format in ["text", "dot", "json"]:
    print(f"\n=== {dump_format.upper()} DUMP ===")
    print(
        model.get_dump(
            fmap="mapping.txt",
            dump_format=dump_format,
        )[0]
    )

# Render and save the tree
xgb.plot_tree(
    model,
    fmap="mapping.txt",
    num_trees=0,
    rankdir="LR",
)

plt.savefig(
    "issue_7993_plot.png",
    dpi=200,
    bbox_inches="tight",
)
plt.close()

print("\nSaved plot to issue_7993_plot.png")
