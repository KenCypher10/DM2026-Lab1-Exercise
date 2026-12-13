I loaded 847 posts and comments about stocks from Reddit(`load_dataset_1`):315 negative, 423 neutral, and 109 positive. Of course, I first check were no missing or blank text entries  (`missing_3`). As the result ,I found that there were  23 repeated text rows. But for this homework analysis,I kept all 847 records for this analysis (`duplicates_4`).

There were 4346 terms and was 99.53% sparse in The document-term matrix (`dtm_5`).The most frequent words included `the` (920 occurrences), `to` (566), and `and` (488) (`term_freq_6`).By setting variance threshold of 0.01,the filter retained 506 terms, or 11.64% of the original vocabulary (`variance_filter_7`).
![Top 10 terms before filtering](../plots/李宥寬_homework_plot_turn40.png)

I project 847 documents into two dimensions using the 506 retained terms by UMAP  (`reduce_umap_8`). And I found that the sentiment colors overlap in the dense region, and a few points sit apart from it. As the result ,the projection shows that these word-count features provide limited visual separation between the sentiment classes in two dimensions.

![UMAP projection colored by sentiment](../plots/李宥寬_homework_plot_reduce_umap_8.png)

In the end,I used TF-IDF vocabulary filtering and then ran Top-K pattern mining on the 315 negative documents (`patterns_9`). The result is that all ten returned patterns were single words. For example, `trump` appeared in 45 documents and `china` in 33. These counts show that  recurring topics within the negative subset.Comparing the same words' document-level rates across all three classes would help determine whether they are especially common in negative posts.

![Top 10 patterns in negative posts by document support](../plots/李宥寬_homework_plot_turn56.png)