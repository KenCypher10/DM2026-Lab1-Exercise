
There are four news groups where I loaded 2257 documents: `soc.religion.christian` (599), `sci.med` (594), `comp.graphics` (584), and `alt.atheism` (480) (`load_dataset_1`). First I check the full text that there aren't missing or blank text (`missing_3`) and duplicate documents (`duplicates_4`). The default document-term matrix had 35788 terms and was 99.547% sparse (`dtm_5`).

Before I filter document,the most frequent terms were common words such as `the`, `of`, and `to` (`term_freq_6`). Ans the variance threshold of 0.01 reduced the vocabulary from 35788 to 5354 terms (`variance_filter_7`). After then, I used Pearson correlation to examine which terms with relationship to membership in `comp.graphics`.By setting an absolute correlation threshold of 0.10, finally retaining 319 of the 5,354 terms (`pearson_filter_10`).


![Top 15 terms before filtering](../plots/李宥寬_agentic-pipeline_plot_turn40.png)

To know the different bewteen PCA and UMAP, I ran  both PCA and UMAP on the same 5354-term matrix produced by the variance filter. The first and second parts of PCA explained 71.60% of the variance, but documents from all four categories overlapped near the origin (`reduce_pca_8`).On the other hand, UMAP showed clearer local groupings, such as a small group of `sci.med` documents on the right and a concentration of `alt.atheism` documents in the upper-right area.The categories still overlapped substantially in the center (`reduce_umap_9`).

![PCA projection after variance filtering](../plots/李宥寬_agentic-pipeline_plot_reduce_pca_8.png)

![UMAP projection after variance filtering](../plots/李宥寬_agentic-pipeline_plot_reduce_umap_9.png)

Finally, I used TF-IDF filtering and Top-K mining to find 10 frequent itemsets in `comp.graphics` (`patterns_11`). The itemset `{subject, lines}` appeared in all 584 documents, while `{subject, lines, organization}` appeared in 560. These terms match the newsgroup headers seen in the document preview. This suggests that keeping the headers influenced which patterns ranked highest. A follow-up analysis could remove the headers and repeat the mining to see whether more graphics-related terms appear.

![Top 10 frequent itemsets in comp.graphics by document support](../plots/李宥寬_agentic-pipeline_plot_turn68.png)