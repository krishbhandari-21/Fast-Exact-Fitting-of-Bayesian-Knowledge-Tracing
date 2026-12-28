# Fast-Exact-Fitting-of-Bayesian-Knowledge-Tracing
Compares forward algorithm, prefix-trie sharing and trie + pruning. All return an exact grid optimum.
Run
./get_data.sh

g++ -O2 -std=c++17 bkt.cpp -o bkt

./bkt data/builder_train.csv data/builder_test.csv
Data
ASSISTments split distributed with https://github.com/chrispiech/DeepKnowledgeTracing

(not redistributed here; the script downloads it).
