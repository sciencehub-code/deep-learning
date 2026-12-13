# Deep Learning from Scratch to Transformers (یادگیری عمیق از پایه تا ترنسفورمر)

Companion Jupyter notebooks for the Persian Deep Learning video training series — from Python & NumPy fundamentals and math intuition through feedforward neural networks, CNNs, Transformers, and a complete video gesture recognition capstone project.

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

All notebooks are self-contained and run completely offline (using built-in datasets and synthetic tensors) without requiring external file downloads.

## Episodes with Code

| Episode | عنوان (Persian Title) | Notebook |
|---:|---|---|
| 02 | ابزار کار: Python، NumPy و Jupyter | [Python, NumPy, and Jupyter basics with speed benchmark](episode-02-python-numpy-jupyter/episode_02.ipynb) |
| 03 | تابع و نمودار | [Functions, graphs, ReLU, Sigmoid, and function composition](episode-03-functions-and-graphs/episode_03.ipynb) |
| 04 | بردار | [Vectors, dot product, and cosine similarity movie recommender](episode-04-vectors/episode_04.ipynb) |
| 05 | ماتریس و تنسور | [Matrices, tensors, rotation geometry, and matrix multiplication](episode-05-matrices-and-tensors/episode_05.ipynb) |
| 06 | مشتق: شیب و نرخ تغییر | [Derivatives, numerical slope, and 1D gradient descent](episode-06-derivatives-and-gradient-descent/episode_06.ipynb) |
| 07 | مشتق جزئی و گرادیان | [Partial derivatives, 2D gradient descent, and contour paths](episode-07-partial-derivatives-and-gradients/episode_07.ipynb) |
| 08 | قاعدهٔ زنجیره‌ای | [Chain rule and step-by-step computational graph gradients](episode-08-chain-rule/episode_08.ipynb) |
| 09 | احتمال: زبان عدم قطعیت | [Probability, Bayes theorem, and Monte Carlo simulation](episode-09-probability-and-bayes/episode_09.ipynb) |
| 10 | آمار توصیفی و توزیع نرمال | [Descriptive statistics, outliers, standardization, and normal distribution](episode-10-descriptive-stats-and-normal-dist/episode_10.ipynb) |
| 11 | لگاریتم، درست‌نمایی و آنتروپی | [Logarithms, log-likelihood, entropy, and cross-entropy loss](episode-11-log-likelihood-and-entropy/episode_11.ipynb) |
| 12 | اولین مدل: رگرسیون خطی | [Linear regression, MSE loss, and manual weight comparison](episode-12-linear-regression/episode_12.ipynb) |
| 13 | آموزش با گرادیان کاهشی | [Training loop from scratch with gradient descent and mini-batch SGD](episode-13-gradient-descent-training-loop/episode_13.ipynb) |
| 14 | طبقه‌بندی دودویی: رگرسیون لجستیک | [Binary classification with logistic regression, sigmoid, and decision boundary](episode-14-logistic-regression/episode_14.ipynb) |
| 15 | چندکلاسه: Softmax و آنتروپی متقاطع | [Multi-class classification with numerically stable Softmax and top-k accuracy](episode-15-softmax-and-cross-entropy/episode_15.ipynb) |
| 16 | از نورون تا شبکه | [From single neuron to two-layer MLP solving XOR with ReLU](episode-16-neuron-to-neural-network/episode_16.ipynb) |
| 17 | پس‌انتشار با دست | [Backpropagation from scratch in NumPy with gradient checking](episode-17-backpropagation-from-scratch/episode_17.ipynb) |
| 18 | آشنایی با PyTorch | [PyTorch tensors, autograd, nn.Module, and XOR training loop](episode-18-pytorch-introduction/episode_18.ipynb) |
| 19 | آموزش یک شبکهٔ کامل | [End-to-end digit classifier with PyTorch Dataset and DataLoader](episode-19-training-complete-network/episode_19.ipynb) |
| 20 | بیش‌برازش و منظم‌سازی | [Overfitting, Dropout, and weight decay regularization experiment](episode-20-overfitting-and-regularization/episode_20.ipynb) |
| 21 | بهینه‌سازها و ترفندهای آموزش | [Comparing SGD, Momentum, Adam, BatchNorm, and cosine scheduler](episode-21-optimizers-and-training-tricks/episode_21.ipynb) |
| 22 | تصویر از نگاه کامپیوتر و کانولوشن | [Images as tensors and 2D convolution edge-detection filters](episode-22-images-and-convolution/episode_22.ipynb) |
| 23 | لایهٔ کانولوشنی | [Conv2d, stride, padding, pooling, and parameter counting](episode-23-convolutional-layers/episode_23.ipynb) |
| 24 | ساخت اولین CNN | [Building and training a PyTorch CNN on handwritten digits](episode-24-building-first-cnn/episode_24.ipynb) |
| 25 | معماری‌های معروف و ResNet | [ResNet residual blocks and gradient flow in 30-layer networks](episode-25-resnet-and-skip-connections/episode_25.ipynb) |
| 26 | افزایش داده و یادگیری انتقالی | [Image data augmentation and transfer learning fine-tuning](episode-26-data-augmentation-transfer-learning/episode_26.ipynb) |
| 27 | از تصویر تا ویدیو | [Video tensors, frame differencing, and keypoint motion extraction](episode-27-image-to-video/episode_27.ipynb) |
| 28 | ارزیابی مدل و تحلیل خطا | [Confusion matrix, macro F1, top-k accuracy, and high-confidence error analysis](episode-28-model-evaluation-error-analysis/episode_28.ipynb) |
| 29 | داده‌های دنباله‌ای و RNN | [Sequential sine-wave prediction comparing RNN and LSTM](episode-29-sequences-and-rnn-lstm/episode_29.ipynb) |
| 30 | توکن و Embedding | [Subword tokenization, PyTorch nn.Embedding, and vector analogies](episode-30-tokens-and-embeddings/episode_30.ipynb) |
| 31 | شهود Attention | [Query-Key-Value attention intuition and weighted value lookup](episode-31-attention-intuition/episode_31.ipynb) |
| 32 | Self-Attention | [Scaled dot-product self-attention and causal masking in PyTorch](episode-32-self-attention/episode_32.ipynb) |
| 33 | چندسر و رمزگذاری موقعیت | [Multi-head attention and learned positional embeddings](episode-33-multi-head-and-positional-encoding/episode_33.ipynb) |
| 34 | بلوک ترنسفورمر | [Pre-Norm Transformer block with residual connections and FFN](episode-34-transformer-block/episode_34.ipynb) |
| 35 | ساخت یک ترنسفورمر کوچک | [Building MiniTransformer with CLS token vs RNN on long-range sequences](episode-35-building-mini-transformer/episode_35.ipynb) |
| 36 | ترنسفورمر برای تصویر و ویدیو | [Patchifying images for ViT and temporal Transformer over video keypoints](episode-36-vision-and-video-transformers/episode_36.ipynb) |
| 37 | مدل‌های ازپیش‌آموزش‌دیده و Fine-Tuning | [Pretrained backbone fine-tuning and learning rate sensitivity](episode-37-pretrained-models-and-fine-tuning/episode_37.ipynb) |
| 38 | تعریف مسئله و انتخاب داده | [Capstone gesture recognition config, label maps, and environment check](episode-38-capstone-problem-definition/episode_38.ipynb) |
| 39 | کاوش داده | [Subject-aware train/val/test split and leakage assertion checks](episode-39-capstone-data-exploration/episode_39.ipynb) |
| 40 | خط لولهٔ پیش‌پردازش | [Keypoint normalization, padding/sampling masks, and PyTorch Dataset](episode-40-capstone-preprocessing-pipeline/episode_40.ipynb) |
| 41 | مدل پایه | [Temporal mean/std MLP baseline and 1-batch overfitting sanity check](episode-41-capstone-baseline-model/episode_41.ipynb) |
| 42 | مدل ترنسفورمر زمانی | [Temporal Transformer with CLS token and padding mask](episode-42-capstone-temporal-transformer/episode_42.ipynb) |
| 43 | آموزش جدی: سخت‌افزار و آزمایش‌ها | [Keypoint augmentation, checkpointing, and controlled experiment logs](episode-43-capstone-training-experiments/episode_43.ipynb) |
| 44 | ارزیابی نهایی و تحلیل خطا | [Final test evaluation, confusion matrices, and positional encoding ablation](episode-44-capstone-final-eval-ablation/episode_44.ipynb) |
| 45 | از مدل تا دمو، و قدم بعدی | [Packaging inference bundle, latency measurement, and Gradio demo prep](episode-45-capstone-model-to-demo/episode_45.ipynb) |
