from tensorflow.keras.models import load_model

model_path = "asl_model.keras"
model = load_model(model_path)


print("\nModel Summary:")
model.summary()


print("\n Model Configuration (Layer names and types):")
for i, layer in enumerate(model.layers):
    print(f"{i+1}. Name: {layer.name}, Type: {type(layer).__name__}, Output Shape: {layer.output_shape}")


print("\n Weights and Biases Shapes per Layer:")
for i, layer in enumerate(model.layers):
    weights = layer.get_weights()
    if weights:
        print(f"\nLayer {i+1}: {layer.name}")
        for j, weight_matrix in enumerate(weights):
            print(f"  - Weight {j+1} shape: {weight_matrix.shape}")
    else:
        print(f"\nLayer {i+1}: {layer.name} has no weights.")


print("\n All model info printed successfully.")