
# Projet : Prédiction des Résultats de Football

## Contexte

Le football est un sport où la prédiction des résultats est particulièrement complexe. L'issue d'un match dépend d'une multitude de facteurs interconnectés : les performances historiques des équipes, l'avantage significatif de jouer à domicile, la forme récente, ainsi que des statistiques avancées comme les tirs et les buts attendus (xG).

Ce projet vise à développer un modèle de prédiction sophistiqué pour les scores des matchs des principales ligues anglaises (Premier League, Championship).

## Approche Méthodologique

Notre approche repose sur la combinaison de deux techniques puissantes pour capturer à la fois les forces fondamentales des équipes et leur dynamique récente :

*   **Le modèle Dixon-Coles :** Il s'agit du cœur de notre système. C'est une approche probabiliste reconnue qui modélise le score d'un match en estimant :
    *   La **force offensive** de chaque équipe.
    *   La **force défensive** de chaque équipe.
    *   L'**avantage de jouer à domicile**.

*   **L'intégration de caractéristiques dynamiques :** Pour affiner les prédictions et tenir compte de la forme actuelle, le modèle de base est enrichi avec des variables supplémentaires. Celles-ci sont calculées sur une **fenêtre glissante** des matchs précédents et incluent :
    *   Les **buts attendus (xG)** marqués en moyenne.
    *   Les **buts encaissés attendus (xGC)** en moyenne.

## Objectif Final

L'objectif est de construire un modèle capable de fournir des **prédictions de scores fiables et nuancées**, tout en conservant une structure **interprétable**. Cette interprétabilité est cruciale pour que les équipes, les analystes sportifs et les parieurs puissent comprendre les forces et faiblesses qui sous-tendent une prédiction.
