# Project: Football Result Prediction

## Context

Football is a sport in which predicting outcomes is particularly complex. The result of a match depends on a multitude of interconnected factors: the historical performance of the teams, the significant home-field advantage, recent form, and advanced statistics such as shots and expected goals (xG).

This project aims to develop a sophisticated prediction model for match scores in major English leagues (Premier League, Championship).

## Methodological Approach

Our approach relies on combining two powerful techniques to capture both the fundamental strengths of the teams and their recent dynamics:

*   **The Dixon-Coles Model:** This forms the core of our system. It is a well-established probabilistic approach that models match scores by estimating:
*   The **attacking strength** of each team. 
*   The **defensive strength** of each team. 
*   The **home-field advantage**.

*   **Integration of Dynamic Features:** To refine predictions and account for current form, the base model is enhanced with additional variables. These are calculated over a **sliding window** of previous matches and include:
*   Average **expected goals (xG)** scored. 
*   Average **expected goals conceded (xGC)**.

## Ultimate Goal

The objective is to build a model capable of providing **reliable and nuanced score predictions** while maintaining an **interpretable** structure. This interpretability is crucial, as it allows teams, sports analysts, and bettors to understand the strengths and weaknesses that underpin a given prediction.
