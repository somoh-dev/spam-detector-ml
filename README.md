# Spam Detector

A machine learning project that classifies emails as spam or not spam. It compares Gaussian Naive Bayes and Random Forest, and tests how feature selection and PCA affect the results. Built with Python and scikit-learn as a school project.

**Best result:** Random Forest reached about 95% accuracy on the test set, and kept it with only 25 of the 57 features.

![Confusion matrices for Naive Bayes and Random Forest on the top 25 features](docs/figures/confusion_matrices.png)

## Dataset

[Spambase](https://archive.ics.uci.edu/dataset/94/spambase) from the UCI Machine Learning Repository: 4,601 emails from 1999, of which 39% are spam. Each email is described by 57 features, mostly word and character frequencies. The notebook downloads it automatically.

## Method

1. **Explore** the data with PCA and t-SNE.
2. **Select features** with Random Forest importance. The top 25 features give 90% of the total importance.
3. **Reduce** those 25 features to 20 components with PCA, which keeps about 90% of the variance.
4. **Classify** with Naive Bayes and Random Forest on all three feature sets, using an 80/20 train-test split.
5. **Cluster** with K-Means to see if spam can be found without labels.
6. **Repeat** the steps on a small dataset of more recent emails from personal inboxes.

![Importance of each feature according to Random Forest](docs/figures/feature_importances.png)

## Results

Accuracy on the test set:

| Features | Naive Bayes | Random Forest |
| --- | --- | --- |
| All 57 | 80.0% | 94.9% |
| Top 25 | 89.3% | 94.7% |
| Top 25 + PCA | 78.7% | 92.0% |

- **Feature selection** helped Naive Bayes the most. Random Forest did equally well with less than half of the features.
- **For spam**, Random Forest on the top 25 features had a precision of 96% and a recall of 91%.
- **PCA** made both classifiers worse. It keeps the directions with the most variance, which are not always the ones that separate spam from non-spam.
- **K-Means** found no useful clusters with all features (adjusted Rand index -0.005), but did much better with the selected features and PCA (0.48).

![K-Means clusters with all features and with the selected features](docs/figures/kmeans_clusters.png)

### Emails from personal inboxes

On 97 emails from personal inboxes, the accuracy was only 55–70%. The test set had just 20 emails, so these numbers are uncertain. The features also describe spam from 1999: words like "george" and "hp" say more about whose inboxes Spambase came from than about spam today.

This dataset is not included, because it was built from private emails. The saved outputs are still in the notebook.

## Run it

You can read the whole notebook with its results directly on GitHub: [spam_detector.ipynb](spam_detector.ipynb).

To run it yourself, you need Python 3.10 or later:

```bash
git clone https://github.com/PersiskaPrinsen/spam-detector-ml.git
cd spam-detector-ml
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook spam_detector.ipynb
```

Part 1 runs from start to finish in a few minutes. The numbers may differ by a few tenths of a percent between versions of scikit-learn. Part 2 stops at its first cell unless you add your own `custom_dataset.csv`; the format is described in the notebook.

## Limitations

- The scaler was fitted on the whole dataset before the split, so a little information from the test set reaches the scaled features.
- The results come from a single train-test split, without cross-validation.
- The model trained on Spambase was not tested on the personal emails. Part 2 trains new models instead.

With more time, the next steps would be to fix these points, build features for modern spam such as links and images, and compare with more models, for example support vector machines or XGBoost.

## References

- Hopkins, M., Reeber, E., Forman, G. & Suermondt, J. (1999). *Spambase* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53G6X
- Müller, A. C. & Guido, S. (2016). *Introduction to Machine Learning with Python*. O'Reilly.
- The code for the t-SNE perplexity plot is based on a [DataCamp tutorial](https://www.datacamp.com/tutorial/introduction-t-sne), and the feature ranking on an [article by Nathan Rosidi](https://nathanrosidi.medium.com/feature-selection-techniques-in-machine-learning-82c2123bd548).
