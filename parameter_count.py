import matplotlib.pyplot as plt

# Model names and parameter counts
models = ['EEGNet', 'Conformer', 'CNN-Only Conformer']
params = [3524, 789816, 671496]

# Create bar chart
plt.figure()
plt.bar(models, params)

# Labels and title
plt.xlabel('Model')
plt.ylabel('Number of Parameters')
plt.title('Model Parameter Count Comparison')

# Optional: annotate bars with values
for i, v in enumerate(params):
    plt.text(i, v, str(v), ha='center', va='bottom')

# Show plot
# Save as PNG
plt.tight_layout()
plt.savefig('parameter_count.png', dpi=300)
#plt.show()