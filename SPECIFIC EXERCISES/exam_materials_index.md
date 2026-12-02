# Exam lookup guide · Official practice materials

Use the first table when you know the task but have forgotten the filename. Open the linked notebook and search for the text in the last column. The notebook directory below covers all 14 notebooks in `course_materials/materials_for_practice`. The final table covers its 9 PDFs.

**Remember the Titanic sequence:** Week 6 explores the passengers. Week 7 predicts who survived. Week 8 changes how batches reach the model. Week 9 decides when to stop training and which model to evaluate.

## From exam wording to the right cell

| If the question asks you to… | Open first | Search inside it | What to take from it |
|---|---|---|---|
| Read a CSV, skip its header and convert strings into numbers | [Week 7 video][v7] | `my_reader = csv.reader` | Read the header with `next`, convert fields and build a float array. Adapt the delimiter to the exam file. Week 6 also shows manual string parsing. |
| Match columns by name and reorder a second table | [Week 5 worksheet][w5] | `index_of_1d` | Exercise 5.3 is the closest analogy. It suggests broadcasting equality and using `argmax` to locate a match. If table rows mean “position in file 2,” reduce over rows with `axis=0`. |
| Assign a class only when two conditions hold | [Week 3 video][v3] | `count_special_numbers_npy` | See the annotated mask built from two comparisons. Its divisibility example uses elementwise “or”. Use `&` when the exam requires both conditions. |
| Reduce a 2D array along the correct axis | [Week 5 video][v5] | `best_selling_prod_idxs` | Each shop is one row. Finding its winning product means comparing columns within that row. Apply the same reasoning to classes within each sample. |
| Find missing values or calculate statistics while ignoring them | [Week 6 video][v6] | `missing_inputs_mask`, `np.nanmean` | Inspect which rows or features contain NaNs, then compute column statistics. |
| Shuffle inputs and labels together, then split | [Week 8 video][v8] | `Random reordering of data points`, `validation_offset` | The text explains permutations. The code shows split boundaries. Use the same row indices for inputs and labels and the ratios in your question. |
| Scale every feature separately | [Week 5 worksheet][w5] | `standardize_along_axis`, `minmax_rescale_per_var` | See expected results for different axes. In an exam pipeline, fit statistics on training rows and reuse them for validation and test. |
| Define a dataset and return one input/label pair | [Week 8 video][v8] | `class BinaryClassificationDataset` | Worked `__len__`, `__getitem__`, dataset construction and the three loaders. |
| Build a binary MLP and calculate binary accuracy | [Week 7 video][v7] | `class BinClassifierMLP`, `def bin_acc_fn` | The model returns a sigmoid probability and uses BCE. Its accuracy helper compares one predicted label with one target per sample. |
| Distinguish storing a loss from backpropagating it | [Week 9 video][v9] | `c.detach()`, `train_losses_in_epoch.append(loss.detach())` | Start with the tiny graph, then find the same idea in the training loop. The original loss still supports `backward()`. |
| Train with patience, restore the best model and evaluate | [Week 9 video][v9] | `best_val_loss`, `test_ys_preds`, `plt.plot(train_losses` | The final training cell records validation loss, copies the best model, restores it, collects all test predictions and plots the learning curves. |
| Calculate ordinary multiclass accuracy | [Week 4 worksheet][w4] | `multiclass_accuracy` | Exercise 4.4 supplies probability matrices, targets and expected scores. Pick one class per row, then calculate the fraction correct. For the mock’s **one-vs-rest macro accuracy**, use the separate formula in Variant B, task G. |
| Choose outputs, target dtype and loss for regression, binary or multiclass | [Week 9 slides][p9] | PDF pp. 81–113 | Side-by-side task comparisons cover losses, final layers, dataset targets and evaluation. The Titanic notebook itself trains a binary classifier. |
| Retrieve five unusual or uncertain samples with their original features | [Week 6 video][v6] | `age_sorter` | Follow the sorted **indices** back to whole passenger rows. For least-confident binary predictions, sort the distance `abs(p - 0.5)` and use the same five indices for inputs, probabilities and labels. |
| Plot probability histograms separately by true class | [Week 6 video][v6] | `age_values_grouped` | Worked grouped histograms use masks and a common range. For the mock, group probabilities by the true budget/premium label and use shared edges from 0 to 1. |
| Calculate histogram counts and bin edges yourself | [Week 5 worksheet][w5] | `Exercise 5.4` | The tests show where values on a bin boundary go and how the final bin includes the maximum. |

## Notebook directory

**Worksheet** means a problem statement with starter cells, hints or tests. **Video** means worked demonstration code. The links open the exact files.

| Notebook | Remember it by | What is inside and where to jump |
|---|---|---|
| [Python self-evaluation][self] | Three Python puzzles | Run-length compression followed by slicing into segments (`compress_and_segment`), vector classes and inheritance (`BoundedVector2D`), and a lazy generator that flattens nested tuples (`flatten_tuple_stream`). Each exercise has test cases. |
| [Week 1 worksheet][w1] | Python containers | Primality, filtering negatives, finding duplicate submissions, rotating a list, normalizing a string for a palindrome test, and inverting a grouped dictionary. Search `An overview of container properties and operations` for the reference section. |
| [Week 2 worksheet][w2] | Build your own iterator | Rectangle/Square classes, an integer sliding window, a gradebook with exceptions, bank account inheritance, and a linked list with an iterator. Search `SlidingWindowIterator` for the expected behavior of `iter` and `next`. |
| [Week 3 video][v3] | Replace a loop with a mask | Benchmarks Python and NumPy matrix multiplication, then counts integers divisible by 3 or 5. The annotated `count_special_numbers_npy` breaks the expression into remainders, Boolean masks and a count. |
| [Week 3 worksheet][w3] | Twelve months in a 1D array | Twenty questions about temperature and rainfall. Practise reductions, seasonal slicing, odd/even months, threshold masks, selecting values from a second array, and any/all/count questions. Search `Total Rainfall in Sub-Zero Months` for the pattern “filter rainfall using temperature.” |
| [Week 4 video][v4] | Sudoku on a 9 × 9 grid | Two implementations of move validation, tests, and extra methods for 3 × 3 blocks, row selection and column masks. Search `can_place` for indexing and `select_cols_where_num_is_present` for filtering columns by a condition. |
| [Week 4 worksheet][w4] | Years × months, then samples × classes | Exercise 4.1 turns weather into 2D reductions. 4.2 decodes a palette-indexed image to RGB. 4.3 builds one-hot rows. 4.4 calculates multiclass accuracy. Jump straight to `one_hot_1d` or `multiclass_accuracy` for classification. |
| [Week 5 video][v5] | Shops × products | Finds each shop’s bestseller, computes profit two ways, calculates break-even quantities and selects profitable shop/product pairs. Search `Total profit (v2)` for adding a singleton dimension, or `np.unravel_index` to turn a flat match back into row/column coordinates. |
| [Week 5 worksheet][w5] | Scale, look up, bin | 5.1 rescales globally, per feature and along an axis. 5.2 standardizes. 5.3 locates first matches, including missing values. 5.4 constructs a histogram. The tests give small inputs with numerical answers. |
| [Week 6 video][v6] | Explore Titanic before training | Manually parses CSV text, encodes categories, inspects NaNs and per-feature statistics, retrieves rows using sorted indices, counts categories, then draws bar charts, grouped histograms and scatter plots. Search `Distribution of continuous variables` for the histogram section. |
| [Week 7 video][v7] | First Titanic classifier | Loads the CSV two ways (`csv.reader` and pandas), fills missing values, splits rows, creates tensors, defines an MLP and logistic regression, then trains with a hand-written minibatch loop. Search `Training - Option 1` for the simplest loop and `bin_acc_fn` for binary accuracy. |
| [Week 8 video][v8] | Three ways to deliver a batch | Compares explicit slicing, a custom iterator/generator, and PyTorch `Dataset` + `DataLoader`. Search `MinibatchIterator`, `minibatch_generator` or `BinaryClassificationDataset`. Also explains imputation, category encoding, shuffling, imbalance and feature scaling. Several preprocessing improvements are discussed in prose; the executable pipeline retains the basic preprocessing from Week 7. |
| [Week 9 video][v9] | Gradients and early stopping | Opens with `np.vectorize` versus `np.where`. Small tensors and `MyLittleModel` illustrate gradients, parameter updates, `detach` and `no_grad`. The Titanic example adds dropout, validation-based early stopping, best-model restoration, full-test BCE/accuracy and learning curves. Search `last_early_stopping_update_ep_idx` for the stopping condition. |
| [Decision-boundary demo][demo] | Moons and spirals | Trains logistic regression and MLPs on synthetic 2D data, scores a grid and plots decision regions. Compares hidden layers and depth, including visible overfitting. Search `make_moons`, `BinaryClassificationModel` or `predict_grid_and_plot`. |

### Two details worth remembering when reusing the code

- **An accuracy question can have different denominators.** Week 7 counts correct binary decisions over samples. Week 4, exercise 4.4 counts correct multiclass decisions over samples. Variant B, task G first scores each class against all the others, then averages those per-class scores.
- **The final test pass in Week 9 is a better reference for an exact dataset mean than its epoch logging.** Search `test_ys_preds = torch.cat` to see all predictions combined before scoring. The epoch code averages batch means equally. With a short last batch, weight each batch mean by its sample count if you need an exact per-sample mean.

## Other files in the folder

The `video_prez.pdf` files are slide decks. Their contents can differ from the same week’s notebook, particularly in Week 6.

| File | When to open it |
|---|---|
| [Development Environment Setup.pdf][setup] | Python environments, package installation, launching Jupyter, and alternative tools such as Colab. |
| [Python3_cheat_sheet.pdf][cheat] | Two-page syntax lookup for Python types, containers, indexing, string formatting and other everyday operations. |
| [Week 3 video slides][p3] | NumPy arrays, dtypes, vectorization, 1D broadcasting, reductions and Boolean indexing. |
| [Week 4 video slides][p4] | Multidimensional arrays, row/column slicing, reductions over an axis and advanced indexing. |
| [Week 5 video slides][p5] | Worked shape diagrams for broadcasting, shop/product calculations and `argmax`. |
| [Week 6 video slides][p6] | Array memory layout, views, strides, reshaping and swapping axes. Open the **notebook** for Titanic histograms. |
| [Week 7 video slides][p7] | NumPy-to-PyTorch conversion, tensor operations, binary MLP structure and a step-by-step training loop. |
| [Week 8 video slides][p8] | Preprocessing order, feature scaling, minibatches, iterators, generators and PyTorch data loading. |
| [Week 9 video slides][p9] | Computational graphs and autograd, `detach`, dropout, the three supervised task types and early stopping. PDF pp. 64–67 cover `detach` and `no_grad`; pp. 114–119 cover early stopping. |

[setup]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/Development%20Environment%20Setup.pdf
[cheat]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/Python3_cheat_sheet.pdf
[w1]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week1_worksheet.ipynb
[w2]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week2_worksheet.ipynb
[v3]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week3_video_notebook.ipynb
[p3]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week3_video_prez.pdf
[w3]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week3_worksheet.ipynb
[v4]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week4_video_notebook.ipynb
[p4]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week4_video_prez.pdf
[w4]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week4_worksheet.ipynb
[v5]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week5_video_notebook.ipynb
[p5]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week5_video_prez.pdf
[w5]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week5_worksheet.ipynb
[v6]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week6_video_notebook.ipynb
[p6]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week6_video_prez.pdf
[v7]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week7_video_notebook.ipynb
[p7]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week7_video_prez.pdf
[v8]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week8_video_notebook.ipynb
[p8]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week8_video_prez.pdf
[v9]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week9_video_notebook.ipynb
[p9]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_practice_week9_video_prez.pdf
[self]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dnd26autumn_selfevaluation_python.ipynb
[demo]: ../OFFICIAL%20MATERIALS/official%20coding%20exam%20simulation%20pack/course_materials/materials_for_practice/dndmsc_nn_learnt_discr_pytorch_en.ipynb
