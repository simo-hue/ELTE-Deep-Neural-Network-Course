# Example topics/questions for Theory test 2 – 2026 Autumn

**Both theory tests and their retakes will be in multiple-choice format. For each question, there will typically be 3 to 6 possible statements, of which AT LEAST ONE will be true. To receive a full score for a question, you must correctly select all true statements and only those. Half score is given for a specific question if exactly one mistake was made AND at least one answer was marked. Note, that selecting an incorrect answer and not selecting a correct answer at the same time counts as two mistakes (e.g., selecting A,B instead of A,C counts as two mistakes, and is therefore not worth any points).**

**Below a list of example questions/topics are given. The examples are not in the multiple-choice format here, however, expect multiple-choice format questions during the test with similar topics. This list is not exhaustive: it provides only examples.**

**Example questions related to Lectures 7 \- 12**

**Metrics**

- Which metrics are suitable to measure the performance of models on regression tasks?  
- Which metrics are suitable to measure the performance of models on binary classification tasks?  
- Which metrics are suitable to measure the performance of models on multi-class classification tasks?  
- What are true positive, false positive, true negative and false negative data points?  
- RMSE, MAE, Accuracy, precision, recall, the F1-score can be used on which types of supervised learning tasks?  
- Computing MSE, MAE, Accuracy, precision, recall, F1-score.  
- What is the size of a confusion matrix?  
- What does the element (i, j) of a confusion matrix represent?  
- What is the sum of elements in a confusion matrix?  
- What is the sum of rows or columns of a confusion matrix?  
- A diagonal confusion matrix corresponds to what?

**Data augmentation**

- What is data augmentation?  
- For what purpose do we use data augmentation?  
- Should data augmentation be applied during training or testing?  
- What kind of transformations can be applied on photos from a cat/dog classification dataset?  
- What kind of transformations can be applied on images from a handwritten digits dataset?  
- What kind of transformations can be applied on a tabular dataset where the rows correspond to individual patients and the columns store their medical properties?  
- What is the purpose of applying noise to the input data?  
- What is the purpose of applying dropout on the input data?  
- How does using dropout influence the training procedure?  
- How does using noise/dropout influence the performance of the trained model?

**Convolutional Networks**

- Why is an MLP network not suitable to learn to process high-resolution images?  
- (Compute the outputs of a discrete 1D convolution operation given an input sequence with length N and a filter vector of length K with numbers.)  
- (Compute the outputs of a discrete 2D convolution operation given an MxN image and a KxL filter with numbers.)  
- (Compute the size of the output of a discrete 1D convolution operation given an input sequence with length N and a filter vector of length K.)  
- (Compute the size of the output of a discrete 2D convolution operation given an MxN image and a KxL filter.)  
- What do we refer to as a heatmap in the context of a convolutional layer?  
- What do we refer to as a filter in the context of a convolutional layer?  
- What are the parameters of a convolutional layer?  
- How many parameters do a convolutional layer have with a single KxL filter (not forgetting bias and assuming a single-channel input)?  
- What is the purpose of a pooling layer?  
- (Compute the outputs of a 2D max pooling layer, given an MxN image with numbers and a KxL block size.)  
- (Compute the outputs of a 2D average pooling layer, given an MxN image with numbers and a KxL block size.)  
- What is the difference between invariance and equivariance? Which property is true for convolutional networks and convolutional layers with respect to translation?  
- How does the output shape of a convolutional layer change if we apply padding (with a width of K, each side) to the input?  
- How does the output shape of a convolutional layer change if we use a stride value greater than 1 in the layer?  
- What are the usual components of a classic (LeNet-style) convolutional neural network? What type of layers does it incorporate?  
- What happens in a convolutional network at the transition from convolutional/polling layers to fully connected layers?  
- Given the formula of a convolutional or pooling layer, what do the different symbols denote in the formula? Which refer to parameters, inputs, outputs?  
- In PyTorch, the usual input or output tensor shape of the convolutional layer is (B, C, H, W). What do the symbols B, C, H, W refer to? Considering the axis lengths for the input tensor of a convolutional layer, how do they relate to the axis lengths of the output tensor for the same layer?


**Unstable gradient problem**

- What is the relationship between the terms “vanishing gradient problem”, “exploding gradient problem” and “unstable gradient problem”?  
- Why is the sigmoid function not ideal for use as an intermediate activation function in deep neural networks?  
- How does Batch normalization work?  
- In what way does Batch normalization mitigate the problem of unstable gradients?  
- Given the formula for Batch normalization, what do the different symbols in the formula refer to? Which are learned as parameters of the network? How do we obtain the values of the other variables in the formula?  
- How do residual networks work?  
- In what way do residual networks mitigate the problem of unstable gradients?  
- Given the formula for residual networks, what do the different symbols in the formula refer to?  
- Are residual networks considered MLPs, convolutional networks or recurrent networks?  
- Let there be a residual network comprising only two fully connected layers, each of which is bypassed by an individual skip connection. Given the lengths of the input and output vectors and the hidden representation, calculate the number of parameters in the network\!

**Transfer learning**

- What is transfer learning and what could be the advantage of training a network in such a way?  
- Is transfer learning expected to be more successful (regarding the final performance of the network on the target task) when the pre-training task and the target task are different from each other or when they are similar to each other?  
- What is weight freezing? How can it be implemented in PyTorch?  
- Given a convolutional network that was pre-trained on the ImageNet dataset, how should we modify its architecture if we intend to fine-tune it for a “cat versus dog” binary classification problem over images? Which layers should be replaced and which should definitely be kept?

**Recurrent Neural Networks**

- Given the two Vanilla RNN equations: What is the shape of the parameter matrices and vectors? In the equations, which symbols correspond to trained parameters and which do not?  
- How does the number of parameters scale in an RNN if we wanted to apply a network to process a sequence with a different length assuming that the size of the individual parameter matrices handling the processing of a single time step do not change?  
- How does the amount of computations needed for the evaluation of a given RNN scale when we change the sequence length?  
- Following the categorization of sequence-based tasks given in the lecture (N → N, 1 → N, N → 1, M → N), which applications could be mentioned as examples for each category?  
- We would like to train an N → N type RNN to predict the next element of a time series based on the previous N elements. The time series contains temperature data. What should the loss function look like?  
- We would like to train an N → N type RNN to predict the next element of a text sequence based on the previous N elements. The text sequence is encoded in a character-based language representation, where true elements (characters) of the sequence are one-hot vectors with the length of the alphabet (including whitespace and special tokens). What should the loss function look like?  
- What does the word “Truncated” refer to in “Truncated Backpropagation Through Time”?  
- Why do we use an \<END\> (or an \<EOS\> \- end of sequence) token when learning to predict the next token of a text with an RNN?  
- What are the steps of generating a new sequence with an RNN trained for next element prediction?  
- We trained an RNN for sequence generation. What techniques can we use to make our network generate sequences with different contents during repeated inferences?  
- How is the Seq2seq RNN model different from the classic N → N RNN model?  
- What applications is the Seq2Seq specifically used for?  
- What are the advantages of the LSTM network architecture compared to the Vanilla RNN model?  
- Compute the number of parameters of a (single hidden layer) Vanilla RNN network given the lengths of the input vectors, the output vectors, the hidden representation and the length of the sequence\!

**Attention-based networks**

- What are the disadvantages of RNNs compared to attention-based networks?  
- In general, why are attention-based networks less prone to the problem of unstable gradients compared to recurrent neural networks?  
- Given the formulas of the Seq2seq attention model (using “additive”/“Bahdanau attention”), which symbols denote the learned parameters of the network, and which refer to values being estimated? Which symbol denotes the attention score? What is the shape of the vectors and matrices in the formula?  
- Given an input sequence of length M and a generated output sequence of length N, a total of how many attention scores are being estimated in a Seq2seq attention model during a full inference of the output sequence?  
- Given an input sequence of length N how many attention scores are being estimated in a (single-head) self-attention layer during the estimation of the output sequence?  
- Given the formulas of the self-attention layer in the form that is using a subscript for the different elements of the sequence, which symbols denote the learned parameters of the network and which refer to estimated values? Which symbol denotes the attention scores? What is the shape of the vectors and matrices in the formula?  
- Given the formulas of the self-attention layer in a fully vectorized form across the sequence, which symbols denote the learned parameters of the network and which refer to estimated values? Which symbol denotes the (vector/matrix of) attention scores? What is the shape of the vectors and matrices in the formula?  
- In the self-attention layer what is the operation that directly produces an individual attention score?  
- How does the number of attention scores scale in a self-attention layer when we change the sequence length?  
- How does the number of attention scores scale in a self-attention layer when we change the sequence length?  
- How does the amount of computations needed for inference in a self-attention layer scale when we change the sequence length?  
- What are the disadvantages of attention-based networks compared to RNNs?

**Representation of natural language**

- How does a character-based language representation work? How are the individual characters encoded usually? What kind of loss function do we usually use when predicting characters?  
- How does a word-based language representation work? How are the individual words encoded usually? What kind of loss function do we usually use when predicting words?  
- What are the disadvantages of character-based language representation regarding machine learning applications?  
- What are the disadvantages of word-based language representation regarding machine learning applications?  
- What is stemming / lemmatization? When is it used in natural language processing?  
- What are the advantages and disadvantages of a subword-based tokenization (e.g., BPE) compared to word-based tokenization?  
- What is the algorithm of the BPE procedure (the learned version being used for modern natural language processing \- from the lecture slides)? How is the vocabulary created?  
- Why is subword tokenization considered a compromise between character-level and word-level tokenization? What are the advantages it keeps from both approaches and the problems it avoids?  
- What is a word embedding? What are the advantages of representing text as a series of word embedding vectors instead of using naive (e.g., one-hot based) representations?  
- What is the objective of a single training step in a Word2Vec model? What is the input and the output and how are they selected from the training text?  
- Given the formula used during the training of a Word2Vec model: Which of the symbols correspond to inputs, outputs and parameters? What are the shapes of the mathematical objects (scalars, vectors, matrices) represented by the symbols? What is the input and the output?  
- How can a previously trained Word2Vec word embedding model be used in conjunction with a neural network to learn some language-based task? What should be the input to the neural network? If the neural network needs to predict a sequence of words in this setting, what type of values do we need to actually predict with the neural network? How do we decode them to get an actual sequence of words?  
- When a neural network is trained on a language based task using a sequence of word embedding vectors as a representation for the output, is the neural network trained for a regression or a classification task?

**Transformers**

- What type of unsupervised learning tasks are used to train various classic Transformer models? What is the input and the output of the network in case of each of these tasks?  
- Why is (causal) masking needed in a decoder-only type classic Transformer model?  
- Why are RNNs naturally protected from future-token leakage during the next-token prediction task, while Transformers require causal masking?  
- What is the difference between self-attention and cross-attention?  
- What is the role of positional encodings in a Transformer network? What would happen if we dropped this component from the model?  
- 

**Unsupervised learning**

- What are the unsupervised learning tasks that we have learned about during the lecture?  
- What is clustering? What is an inherent problem of clustering that we have learned about?  
- What is the aim of the unsupervised learning task of compression / dimensionality reduction?  
- What is an autoencoder? How is it related to neural networks?  
- When we apply an autoencoder for the task of compression, how do we prevent the network from learning the identity mapping in a trivial way?  
- When we apply an autoencoder for the task of compression, what are the true labels? Where does the compressed representation appear in the network?  
- When we apply an autoencoder for the task of compression, what does a loss value of zero mean regarding the reconstructed sample (assuming a MSE loss)?  
- What is the aim of the unsupervised learning task of denoising?  
- When we apply an autoencoder for the task of denoising, what are the inputs?   
- When we apply an autoencoder for the task of denoising, what are the true labels?   
- What is the aim of the unsupervised learning task of sample generation?  
- What unsupervised learning tasks are used as pre-training tasks for large language models?