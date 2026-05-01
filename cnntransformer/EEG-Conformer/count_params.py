from conformer import CompactConformer, Conformer, CNNOnlyConformer


NUM_CLASSES = 4
DEVICE = "cpu"


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    return total_params, trainable_params, non_trainable_params

big_conformer = Conformer(
    emb_size=40,
    depth=6,
    n_classes=NUM_CLASSES,
).to(DEVICE)

total_params1, trainable_params1, non_trainable_params1 = count_parameters(big_conformer)

print("Conformer (6 depth,40 filters)")
print("Total params:", total_params1)
print("Trainable params:", trainable_params1)
print("Non-trainable params:", non_trainable_params1)

model = CompactConformer(
    emb_size=8,
    depth=1,
    n_classes=NUM_CLASSES,
).to(DEVICE)


total_params, trainable_params, non_trainable_params = count_parameters(model)

print("Compact Conformer (1 depth,8 filters)")
print("Total params:", total_params)
print("Trainable params:", trainable_params)
print("Non-trainable params:", non_trainable_params)


cnn_model = CNNOnlyConformer(
    emb_size=40,
    n_classes=NUM_CLASSES,
).to(DEVICE)


total_params2, trainable_params2, non_trainable_params2 = count_parameters(cnn_model)

print("CNN only Conformer (40 filters)")
print("Total params:", total_params2)
print("Trainable params:", trainable_params2)
print("Non-trainable params:", non_trainable_params2)