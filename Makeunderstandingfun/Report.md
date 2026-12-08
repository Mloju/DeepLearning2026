# Project Learning Report: Building `makemore`

## Character-Level Language Modeling with Bigram Models, MLPs, Activations, Gradients, and Model Experiments

**Learning resource:** Andrej Karpathy, *The spelled-out intro to
language modeling: building makemore*\
**Project focus:** Understanding how a character-level language model
learns patterns in names and generates new name-like sequences.

------------------------------------------------------------------------

## 1. Project Overview

This project explored the foundations of language modeling by following
Andrej Karpathy's *makemore* series. The objective was to understand how
a computer can learn patterns from a collection of names and use those
patterns to predict the next character in a sequence.

The work progressed from a simple bigram model to a multilayer
perceptron (MLP), followed by experiments with activations, gradients,
parameter initialization, batch normalization, and model architecture.
Each stage introduced a more advanced way of representing context and
improving the model's predictions.

The main learning outcome was understanding the overall process behind a
language model: preparing text data, representing characters
numerically, passing information through a model, producing
probabilities, measuring prediction error, and adjusting parameters
during training. I also began experimenting with model dimensions and
using validation loss to compare configurations.

## 2. Learning Objectives

The project was used to develop an understanding of how to:

-   Represent names as sequences of individual characters.
-   Build training examples from neighbouring characters.
-   Use a bigram model to estimate next-character probabilities.
-   Understand why a model using only one previous character has limited
    context.
-   Extend the context using an MLP that considers multiple previous
    characters.
-   Understand character embeddings, hidden layers, and activation
    functions.
-   Follow the forward pass from input characters to output
    probabilities.
-   Understand loss, gradients, backpropagation, and gradient descent.
-   Explore how initialization and activation behaviour affect training.
-   Recognize the role of batch normalization in stabilizing
    activations.
-   Experiment with embedding and hidden-layer dimensions.
-   Use validation loss to compare model configurations and assess
    performance on held-out data.

## 3. Part One: Character-Level Language Modeling and the Bigram Model

### 3.1 Understanding the task

The `makemore` project uses a dataset of names. Instead of treating each
name as one indivisible word, the model treats it as a sequence of
characters.

For example, the name `emma` can be represented as:

`e → m → m → a`

The model's task is to predict the next character based on the character
or characters it has already received. A special start marker and end
marker are also used so that the model can learn how names begin and
when they finish.

This is called **character-level language modeling** because the basic
units being processed are individual characters.

### 3.2 Building a bigram model

A bigram is a pair of consecutive characters. For example, the name
`emma` contains the pairs:

-   `em`
-   `mm`
-   `ma`

With start and end markers included, the sequence also teaches the model
about the beginning and ending of a name.

The first model learns by counting how frequently each character is
followed by another character in the dataset. These counts can be stored
in a dictionary or in a two-dimensional matrix. The rows represent the
previous character and the columns represent the possible next
characters.

The counts are then normalized into probabilities. For example, if a
character is followed by `n` in many examples and by `s` in fewer
examples, the model assigns a higher probability to `n` than to `s` in
that context.

### 3.3 Generating names

To generate a name, the model starts with the beginning marker. It uses
the probability distribution for the current character to sample a next
character. The selected character becomes the input for the next
prediction. This continues until the model selects the end marker.

The generated names can sound name-like without necessarily being real
or correctly spelled names. This is an expected limitation of a simple
statistical model: it learns frequent local character patterns, not the
full meaning, spelling rules, or cultural context of names.

### 3.4 What I learned from the bigram model

The bigram model introduced the central idea of language modeling:
predicting what comes next based on what has already appeared. It also
showed that a single name contains several training examples because
every neighbouring character pair provides information about a possible
next character.

However, the model only considers one previous character. It cannot use
a longer sequence to distinguish between contexts that share the same
final character. This limited context helps explain why its generated
names may contain unrealistic combinations.

## 4. Part Two: Moving from Bigrams to a Multilayer Perceptron

### 4.1 Why move beyond the bigram model?

The next stage introduced a multilayer perceptron (MLP). The purpose was
to give the model more context when predicting the next character.

Rather than relying on only the immediately previous character, the MLP
uses a fixed-length sequence of previous characters. In the version
studied, the context includes three characters.

For example, the model can use a context such as `emm` to predict the
next character `a`. This gives the model more information than a bigram
model receives.

### 4.2 Preparing the training examples

Each training example contains:

-   **Input (`X`):** the preceding character or character sequence.
-   **Target (`Y`):** the correct next character.

The characters are converted into numerical identifiers so they can be
processed by the model. The model then uses an embedding table to look
up a learned numerical representation for each character.

### 4.3 Character embeddings

An embedding is a learned vector representation of a character. Instead
of working only with a character's integer ID, the model looks up a
vector of numbers for that character.

The embedding table is initially populated with values, and training
adjusts those values. Over time, the vectors can become useful
representations for the prediction task.

For a context of three characters, the model retrieves three embedding
vectors and combines them into one input representation for the next
layer.

The important connection is that the embedding layer turns discrete
character identities into numerical information that the neural network
can learn from.

### 4.4 Hidden layer and activation

The combined embeddings are passed into a hidden layer. The hidden layer
applies learned weights and biases to transform the input into a new set
of values called hidden activations.

An activation function, such as `tanh`, is then applied. The activation
function introduces non-linearity, allowing the network to learn more
complex relationships than a stack of linear operations alone.

The hidden layer is an intermediate stage: it transforms the character
information into features that help the model decide which character
should come next.

### 4.5 Output layer and probabilities

The hidden activations are passed to an output layer. The output layer
produces a score, called a **logit**, for each possible next character.

A softmax operation converts these scores into probabilities. The
probabilities represent the model's current estimates of which character
is likely to come next.

The model can then sample from this probability distribution to generate
a character.

### 4.6 The forward-pass process

The MLP's forward pass can be understood as the following sequence:

1.  Take the input character context.
2.  Look up the embedding vector for each character.
3.  Combine the embeddings into one representation.
4.  Pass the representation through the hidden layer.
5.  Apply the activation function.
6.  Pass the hidden activations through the output layer.
7.  Convert the output scores into probabilities.
8.  Compare the prediction with the correct next character by
    calculating the loss.

This helped me understand that embeddings, hidden layers, activations,
and output probabilities are connected stages in one prediction process.
Each stage transforms the information so the model can make its
next-character prediction.

## 5. Part Three: Activations, Gradients, Initialization, and Batch Normalization

Part Three focused on understanding why a neural network may not train
effectively at first and how its internal behaviour can be inspected and
improved.

### 5.1 Activations and pre-activations

A **pre-activation** is the value calculated by a layer before the
activation function is applied. An **activation** is the value after
applying a function such as `tanh`.

These values matter because they influence what information moves
through the network. If the values entering `tanh` become too large in
magnitude, the outputs can approach the limits of the function. This is
known as saturation.

When `tanh` is saturated, its gradients can become very small. This can
make it difficult for earlier layers to learn effectively.

### 5.2 Gradients and backpropagation

A gradient indicates how a small change in a model parameter affects the
loss. Backpropagation calculates these gradients by working backwards
through the operations in the network.

Gradient descent then uses the calculated gradients to update the
model's parameters, including weights and biases, with the aim of
reducing the loss.

The training cycle is:

**Forward pass → Calculate loss → Backpropagation → Parameter update →
Repeat**

Understanding this cycle helped connect the prediction process to the
learning process. The forward pass produces a prediction, while
backpropagation and gradient descent help the model improve its future
predictions.

### 5.3 Activation functions: `tanh` and ReLU

The videos introduced activation functions as an important part of
neural network design.

-   **`tanh`:** produces values between -1 and 1. It introduces
    non-linearity, but can saturate when its input values become very
    large or very small.
-   **ReLU:** returns zero for negative inputs and the input itself for
    positive inputs. It is another way to introduce non-linearity,
    although it has its own considerations during initialization and
    training.

The choice of activation function affects the values flowing through the
network and the gradients used to update its parameters.

### 5.4 Weight and bias initialization

Initialization refers to the values assigned to weights and biases
before training begins. The starting values matter because they affect
the initial activations, predictions, and gradients.

For example, initializing output biases to zero gives the model a
neutral starting contribution from those biases. The biases are still
trainable and can change during optimization.

The experiments and explanations in this stage showed why initialization
should be considered carefully rather than treating starting values as
unimportant.

### 5.5 Batch normalization

Batch normalization is used to help control the distribution of values
flowing through a network. It normalizes activations using statistics
calculated from a mini-batch during training, then applies learnable
scale and shift parameters.

The purpose is to make training more stable and help the network learn
effectively. It also introduces a distinction between training and
inference: during training, batch statistics are used and running
statistics are maintained for use during inference.

### 5.6 Initial parameter experiments

I explored the code by changing parameter values, including weights and
biases, to observe whether the model's behaviour changed. This was
useful for seeing that the model's output is affected by its parameters
and that initialization can influence the starting behaviour of the
network.

These initial changes were exploratory rather than a formal comparison
of model performance. They helped me become more comfortable adjusting
model settings and observing the effects.

### 5.7 Experiment: Comparing embedding size and hidden-layer dimensions

I then carried out a more structured experiment to compare two MLP
configurations. The purpose was to see how changing the amount of
information used to represent each character and the size of the hidden
layer affected prediction performance.

Both models used a three-character context and were trained for 20,000
steps using the same data split and matching random batches.

  ---------------------------------------------------------------------------------
  Configuration       Embedding        Hidden `W1` shape   `b1` shape    Validation
                           size       neurons                                  loss
  --------------- ------------- ------------- ------------ ---------- -------------
  Model A                     2           100 `(6, 100)`   `(100,)`          2.3855

  Model B                    10            50 `(30, 50)`   `(50,)`       **2.3037**
  ---------------------------------------------------------------------------------

For Model A, each of the three context characters was represented by two
numbers. This produced six input values for the hidden layer, giving
`W1` a shape of `(6, 100)` and the bias a shape of `(100,)`.

For Model B, each character was represented by ten numbers. With three
characters in the context, this produced thirty input values. The hidden
layer contained fifty neurons, so `W1` had a shape of `(30, 50)` and the
bias had a shape of `(50,)`. The pair `(10, 50)` therefore describes the
embedding size and hidden-layer size, not the shape of the bias.

Model A achieved a validation loss of **2.3855**, while Model B achieved
**2.3037**. Model B's validation loss was lower by **0.0818**, which is
approximately a **3.43% reduction** relative to Model A's validation
loss.

Because lower validation loss indicates better predictions on the
held-out validation data, Model B performed better in this experiment.
This suggests that the configuration with larger character embeddings
and a smaller hidden layer was more effective for next-character
prediction in this particular run.

However, the experiment changed two settings at the same time: embedding
size increased from 2 to 10, while hidden size decreased from 100 to 50.
Therefore, the result does not prove that the larger embedding alone
caused the improvement. Separate experiments changing one setting at a
time would be needed to identify the contribution of each setting.

The validation result also does not, by itself, prove that Model B
generates names that look more natural. Validation loss measures
next-character prediction performance on held-out examples.
Generated-name quality should be examined separately by sampling names
from both trained models under the same generation settings and
comparing their outputs.

This experiment helped me understand that a model with more hidden
neurons is not automatically better. The way characters are represented
and the way the network processes those representations both matter. It
also gave me practical experience using validation loss to compare model
configurations rather than relying only on how the architecture looks.

## 6. Connecting the Three Stages

The three stages build on one another:

  -----------------------------------------------------------------------
  Stage                   Main approach           What it contributes
  ----------------------- ----------------------- -----------------------
  Part One                Bigram model            Learns next-character
                                                  patterns by counting
                                                  consecutive character
                                                  pairs

  Part Two                MLP                     Uses a longer character
                                                  context, learned
                                                  embeddings, hidden
                                                  layers, and activation
                                                  functions

  Part Three              Training and            Examines activations
                          optimization            and gradients, and
                          improvements            explores initialization
                                                  and batch normalization

  Architecture experiment Compare embedding and   Uses validation loss to
                          hidden sizes            assess how different
                                                  model dimensions affect
                                                  held-out predictions
  -----------------------------------------------------------------------

The overall objective remains the same throughout: predict the next
character. What changes is how much context the model can use and how
its internal parameters are learned and improved.

The bigram model provides a simple statistical baseline. The MLP extends
the context and learns numerical representations. The later work
examines how to make the neural network's training process more stable
and effective. The architecture experiment adds another layer of
learning by testing how model design choices affect validation
performance.

## 7. Key Concepts I Have Learned

Through this project, I have developed an introductory understanding of
the following concepts:

-   **Language modeling:** predicting the next unit in a sequence.
-   **Bigram modeling:** predicting a character using the immediately
    preceding character.
-   **Context length:** the number of previous characters used to make a
    prediction.
-   **Embedding:** a learned vector representation of a character.
-   **Hidden layer:** an intermediate neural network layer that
    transforms the input representation.
-   **Activation function:** introduces non-linearity into the network.
-   **Forward pass:** the process of moving input data through the model
    to produce predictions.
-   **Softmax:** converts output scores into a probability distribution.
-   **Loss:** measures how well the model's predictions match the
    correct targets.
-   **Validation loss:** measures prediction performance on held-out
    data not used for training.
-   **Gradient:** measures how a parameter affects the loss.
-   **Backpropagation:** calculates gradients through the network.
-   **Gradient descent:** uses gradients to update parameters.
-   **Initialization:** sets the starting values of model parameters.
-   **Batch normalization:** normalizes layer activations using batch
    statistics and learnable scale and shift parameters.
-   **Generalization:** the ability of a model to make useful
    predictions on data it did not train on.

## 8. Challenges and Areas for Further Learning

Although I understand the overall flow of the model, some of the
mathematical and implementation details still require further practice.
In particular, I want to become more confident in interpreting tensor
dimensions, understanding how gradients are calculated, and explaining
how initialization affects the flow of activations through different
layers.

I also want to improve my ability to read the code and connect each
operation to its role in the model, rather than simply following the
code line by line. The experiments with weights, biases, embedding size,
and hidden-layer size were useful first steps. More controlled
experiments changing one setting at a time, tracking validation loss,
and comparing generated outputs would help me evaluate changes more
systematically.

## 9. Conclusion and Personal Reflection

Working through the *makemore* series has helped me build a clearer
understanding of how language models learn from sequences of characters.
I began with the basic idea that a model can use previous characters to
predict the next character. From there, I learned how a bigram model
uses character counts and probabilities, and why its limited context can
lead to imperfect name generation.

Moving to the MLP helped me understand how a model can use a longer
character context and how embeddings, hidden layers, activation
functions, and output probabilities work together. Part Three extended
this understanding by showing that making predictions is only one part
of building a neural network. The model must also be trained carefully,
which involves calculating loss, using backpropagation to obtain
gradients, and updating weights and biases. Initialization, activation
behaviour, and batch normalization also influence the training process.

I also began applying these ideas through experiments. In one
comparison, I tested a model with an embedding size of 2 and 100 hidden
neurons against a model with an embedding size of 10 and 50 hidden
neurons. The second configuration achieved a lower validation loss
(2.3037 compared with 2.3855), suggesting better next-character
prediction on the held-out data in that run. This helped me see how
architecture choices can affect model performance and why validation
loss is useful when comparing models. I understand that generated names
still need to be inspected separately before deciding which model
produces more convincing outputs.

I am still developing confidence with some of the technical and
mathematical details, but I can now recognize how several concepts
connect to form a complete learning process. I was able to explore the
code, change parameter values, and interpret a measured comparison
between two configurations. Overall, this project has provided a
practical introduction to language modeling and strengthened my
understanding of neural network concepts covered in class.

## 10. Suggested Next Steps

To build on this work, I plan to:

1.  Re-run the notebook and explain each major code block in my own
    words.
2.  Compare embedding sizes while keeping hidden-layer size fixed.
3.  Compare hidden-layer sizes while keeping embedding size fixed.
4.  Generate names from both Model A and Model B using the same sampling
    settings and compare their outputs.
5.  Track training and validation loss when changing model settings.
6.  Practise interpreting tensor shapes throughout the forward pass.
7.  Continue with the next makemore lessons to understand more advanced
    language-model architectures.

**Project status:** Learning and experimentation completed through the
introductory bigram, MLP, activations/gradients, and an initial
architecture comparison. Further controlled experiments and
generated-name evaluation remain ongoing.
