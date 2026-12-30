#!/bin/sh
set -e
mkdir -p data
for f in builder_train builder_test; do
  curl -fL -o data/$f.csv https://raw.githubusercontent.com/chrispiech/DeepKnowledgeTracing/master/data/assistments/$f.csv
done
