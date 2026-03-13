## NUS PHM5009 Course Project

&#x20;

### Prostate Cancer Patch Classification

#### Background:

Prostate cancer ranks among the most common cancers in men globally. Since the 1960s, the Gleason grading system has remained the most robust diagnostic and prognostic standard for these patients. This method involves evaluating lesion levels of prostate cancer through microscopic inspection of stained biopsy tissue and estimating the Gleason score. However, identifying cellular and glandular patterns for Gleason grading is time-consuming for pathologists, requiring extensive training and suffering from limited inter-pathologist reproducibility.

With the advent of digital scanners, computer-aided diagnosis methods based on convolutional neural networks (CNNs) have gained prominence in medical image segmentation and detection.

Keywords: Prostate Cancer, Gleason Patterns, Digital Pathology, Deep Learning

#### Assessment Aim:

This project aims to develop a model capable of classifying patches of distinct Gleason Patterns within a Hematoxylin and Eosin (H&E)-stained prostate histological image dataset.

#### Objectives:

●      Gain practical experience training a Deep Learning (DL) or Machine Learning (ML) classification model using any programming language.

●      Learn techniques for tuning hyperparameters of a DL or ML model.

●      Address challenges associated with imbalanced dataset.

#### Dataset:

Samples were collected from National University Hospital and scanned at 20x magnification (~0.5um/pixel) using an Akoya Biosciences Scanner within IMCB, A*STAR. Pathologists manually drew and labelled different Gleason Patterns on large whole slide images using A!HistoNotes (an annotation platform developed by CDPL team of BII). Following mask extraction, these annotations were cropped into 251x251 pixel patches.

&#x20;

The dataset comprises five categories:

·      Stroma

·      Normal

·      Gleason Pattern 3

·      Gleason Pattern 4

·      Gleason Pattern 5

Stroma and Normal are benign tissues, while Gleason Pattern 3-5 indicate malignancy. The training set holds 800 patches for Stroma, Normal, and Gleason Pattern 3, Gleason Pattern 4, respectively; and 400 patches for Gleason Patterns 5. The test set holds 200 patches for each class.



#### Submission:

&#x20;A 6-page report detailing your methods and results. Model performance should be comprehensively evaluated using metrics including Confusion Matrix, F1 score, Precision, Recall, and any other relevant metrics, such as Sensitivity and Specificity. Please also consider the concept of Optimization and Generalization and how the variations will impact the model performance
