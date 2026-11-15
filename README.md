# README for Aveni CAI
Mini explanation of each file!

## General Notes
* There are multiple config files, and config.py routes to whichever config file you are using. This was done to avoid having to add argument parsing to each file, and instead outsourcing it to just the middleman config file. 
* If you want any extra data, or model parameters, or results, let me know and I'll add them! More details [here](https://docs.google.com/document/d/1mZNw0FS5199iE63L1qrN9FYk8BIKi-mHs7KfCjN-MSg/edit?usp=sharing), particularly the "Results" tab. 

## Notes on files
### train.py
Training script, uses ORPO, saves a trained model

### prompts.py
Prompts and checklists (embedded in the promts), some more archaic/moved elsewhere (described below). Most important at this point are the eval (aka evaluation) prompts, which are used for model evaluation.

### gen_test_prompts.py and gen_train_prompts.py
Prompts to generate and evaluate prompts for the train and test sets. Both use functions to put prompts together to reduce repetition within the file. Used by test set and training set generation files. Prompts here that have crossover to prompts.py are updated versions of the ones in prompts.py

### gen_testset.py
Uses an ELM hosted model, Gemini, and a Together AI hosted model (can be changed to use whatever models you want though) to generate a test set. This was used to generate the current testset.

### async_gen.py CHANGE NAME
Training set generation. Two judgement modes, judge by "part" assigns each judge a different part (prompt, chosen, or rejected) to evaluate. Judge by "whole" (we mainly use this!) has each judge evaluate the entire response as a whole. 

### debate_eval.py
Evaluation using debate method. Two options: "debate" has models debate each response with a back and forth conversation; "triple_and_debate" (mainly use this one) has three judges and they debate on disagreements.

### .sh files
run_avenibench.sh - runs avenibench testing
run_cross_eval.sh - runs the evaluation of both a base and trained model on a given dataset
run_data_gen.sh - runs data generation
run_gen_testset.sh - runs gen_testset.py
run_train.sh - runs training





