# Accuracy-Efficiency Tradeoffs of Attention vs Convolution for EEG Motor Decoding

This repository contains the code for my COMP 690 Final Project. 

Abstract:
Electroencephalography (EEG) is widely used in brain–computer interface (BCI) systems for decoding motor imagery (MI) signals into intended actions. Deep learning approaches, particularly convolutional neural networks (CNNs) and transformer-based models, have shown strong performance in this field, but the tradeoff between accuracy and efficiency remain unclear. This work compares three architectures for EEG motor decoding: EEGNet, EEG-Conformer, and an ablated EEG-Conformer without attention. Using the BCI Competition IV 2a dataset, we evaluate these models across accuracy, per-class performance, parameter count, and inference latency. We also investigate how the classification head of EEG-Conformer impacts performance. Our results show that EEGNet achieves the highest baseline accuracy, outperforming the original EEG-Conformer in our environment. However, modifying the classification head significantly improves both accuracy and efficiency for Conformer-based models.  We also frame our analysis and findings through system design principles (STEADY). We show that increased architectural complexity does not necessarily translate to better performance in EEG decoding tasks.

To reproduce my results, make sure the required libraries are installed. 

preprocess.py is the preprocessing script for the EEG data

## EEGNet
1) Navigate to the CNN\arl-eegmodels directory

eeg_additional_analysis.py contains the script used to produce the overall accuracy, kappa, and per class accuracies

eeg_latency.py contains the script that evaluates inference latency and parameter count

## EEG-Conformer
2) Navigate to the CNNTransformer\EEG-Conformer directory

conformer.py - contains the code for the normal model and CNNOnlyConformer

Line 189 is where the fully connected layer is defined. To switch out the heads, comment out line 200 and the self.fc and replace self.fc with self.clshead. To switch them back follow those steps in the reverse order.

conformer_latency.py - contains script used to test latency and parameter count, change csv output to be a different file to prevent overwriting

conformer_analysis.py - contains script that trains/tests and reports accuracy for csvs. Use steps above when switching classification head to prevent overwriting of results.