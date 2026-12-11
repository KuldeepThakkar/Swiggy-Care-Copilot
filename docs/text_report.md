# Text report (Part C)

## 1. Text cleaning
`clean_text` returns a list of tokens; `preprocess` returns a string of stemmed non-stop-word tokens. Checked on all 900 tickets: no web address, mention, hashtag, order reference, punctuation or digit remains.
Stop words: scikit-learn's English list minus the negations not/no/never/nor (a ticket that says an order has *not* arrived must keep that word).

| original | clean_text | preprocess |
|---|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975 | my order is very late it was supposed to arrive minutes ago very disappointed | order late suppos arriv minut ago disappoint |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verif stuck continu |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |

Words where stemming and lemmatization differ (lemmas from simplemma, used here only for this comparison):

| word | count | stem (chosen) | lemma (not chosen) |
|---|---|---|---|
| received | 86 | receiv | receive |
| solution | 83 | solut | solution |
| delivery | 83 | deliveri | delivery |

**Chosen: stemming (Porter).** For routing we only need words of the same family (deliver, delivered, delivery) to land on the same feature, and a stem does that with no dictionary and no extra download. Stems need not be real words, which does not matter because nobody reads the features; a lemmatizer can leave related forms apart and is slower.

## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets)
Vocabulary size: **173**

| matrix | shape | zero_cells_pct |
|---|---|---|
| Bag of Words | (900, 173) | 95.990 |
| TF-IDF | (900, 173) | 95.990 |

### tfidf_manual by hand
Ticket index 0 (id T0545): "I was promised a refund but nothing has come back to my account, very disappointed!!!" -> preprocessed: `promis refund come account disappoint`. Term: `refund`.
- count of term in document = 1; total terms in document = 5; tf = 1/5 = 0.2000
- total documents N = 900; documents containing the term = 129; idf = ln(900/129) = 1.9426
- tf-idf = 0.2000 x 1.9426 = **0.3885**; `tfidf_manual` returns **0.3885**

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term | tfidf_manual |
|---|---|
| come | 0.717 |
| promis | 0.563 |
| account | 0.523 |
| disappoint | 0.508 |
| refund | 0.389 |

## 3. Class balance

| category | tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + logistic regression
Split 80/20 stratified on category, random_state=42 (720 train / 180 test). The vectoriser is fitted on training tickets only (inside the pipeline). C=10 was fixed in advance, not tuned.

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| app_or_account | 0.933 | 0.933 | 0.933 | 30 |
| food_quality | 1.000 | 1.000 | 1.000 | 30 |
| late_delivery | 0.935 | 0.967 | 0.951 | 30 |
| payment_failure | 0.938 | 1.000 | 0.968 | 30 |
| refund_status | 1.000 | 0.900 | 0.947 | 30 |
| wrong_or_missing_item | 0.967 | 0.967 | 0.967 | 30 |

**Macro-F1: 0.9610**

| true \ predicted | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| true food_quality | 0 | 30 | 0 | 0 | 0 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| true wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: MiniLM sentence embeddings + PyTorch network
Embeddings: all-MiniLM-L6-v2 on lightly cleaned text (`clean_string`, not stemmed), matrix shape (900, 384) (asserted 384 columns). Same split as classifier 1.
Network: Linear(384,128) -> ReLU -> Dropout(0.3) -> Linear(128,6); `nn.CrossEntropyLoss` on raw logits; Adam, learning rate 0.003; 150 epochs, batch size 64; loop order: zero_grad, forward, loss, backward, step.
Regularization: dropout 0.3 (stops the small network relying on single hidden units) and weight decay 0.0001 (keeps weights small). Evaluation uses `net.eval()` and `torch.no_grad()`.

Training loss every 10 epochs:

| epoch | train_loss |
|---|---|
| 10 | 0.083 |
| 20 | 0.035 |
| 30 | 0.025 |
| 40 | 0.019 |
| 50 | 0.014 |
| 60 | 0.013 |
| 70 | 0.010 |
| 80 | 0.012 |
| 90 | 0.009 |
| 100 | 0.012 |
| 110 | 0.009 |
| 120 | 0.007 |
| 130 | 0.015 |
| 140 | 0.008 |
| 150 | 0.008 |

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| app_or_account | 0.935 | 0.967 | 0.951 | 30 |
| food_quality | 1.000 | 0.967 | 0.983 | 30 |
| late_delivery | 1.000 | 0.967 | 0.983 | 30 |
| payment_failure | 0.968 | 1.000 | 0.984 | 30 |
| refund_status | 0.967 | 0.967 | 0.967 | 30 |
| wrong_or_missing_item | 1.000 | 1.000 | 1.000 | 30 |

**Macro-F1: 0.9779** (train macro-F1 1.0000)

| true \ predicted | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| true wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Overfitting: the loss falls from 0.0831 to 0.0082 over training, and the train macro-F1 (1.000) versus test macro-F1 (0.978) differ by 0.022, which shows how much the network has memorised training tickets. A small gap means dropout and weight decay are enough; a large one would call for fewer epochs or stronger regularization.

## 6. Comparison and error analysis
Test macro-F1 and per-class F1:

| class | tfidf_lr_f1 | mlp_f1 |
|---|---|---|
| app_or_account | 0.933 | 0.951 |
| food_quality | 1.000 | 0.983 |
| late_delivery | 0.951 | 0.983 |
| payment_failure | 0.968 | 0.984 |
| refund_status | 0.947 | 0.967 |
| wrong_or_missing_item | 0.967 | 1.000 |
| MACRO-F1 | 0.961 | 0.978 |

Wrong test predictions (the better classifier's errors first, then the other's; 8 distinct tickets listed). The causes were assigned by a simple rule (a ', also ...' clause means a second complaint; otherwise vocabulary overlap) and should be read and edited by the author.

| classifier | ticket_id | ticket_text | true | predicted | likely cause |
|---|---|---|---|---|---|
| MLP | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | second distracting complaint ('also ...') pulls the text towards app_or_account |
| MLP | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | second distracting complaint ('also ...') pulls the text towards refund_status |
| MLP | T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | second distracting complaint ('also ...') pulls the text towards app_or_account |
| MLP | T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | second distracting complaint ('also ...') pulls the text towards payment_failure |
| TF-IDF+LR | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | second distracting complaint ('also ...') pulls the text towards wrong_or_missing_item |
| TF-IDF+LR | T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | second distracting complaint ('also ...') pulls the text towards payment_failure |
| TF-IDF+LR | T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | second distracting complaint ('also ...') pulls the text towards late_delivery |
| TF-IDF+LR | T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | second distracting complaint ('also ...') pulls the text towards late_delivery |

**Chosen for routing in Parts E and F: MLP** (higher test macro-F1). Limitation: this choice is made on the test set (one of the two allowed exceptions). It needs the embedding model loaded at serving time.

`classify_ticket("my order has not arrived and it is late")` -> late_delivery (confidence 1.000)
