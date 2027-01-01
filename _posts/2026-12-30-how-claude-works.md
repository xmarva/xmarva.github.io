---
layout: post
title: "How Claude works and why it is so smart"
date: 2026-12-30 00:00:00
last_updated: 2026-12-30
description: "Between a question and its answer, researchers found a word inside Claude that nobody had written, and swapped it for another. Where the model gets its wits, why it makes things up and what it needs a scratchpad for"
seo_description: "How Claude works inside, from predicting tokens to a workspace of silent words, planning, thinking on paper and agents, and what makes it so smart."
tags: [claude, llm, interpretability, ai, cognitive-science, agents]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/how-claude-works/cover.png
og_image: https://modelsofmind.com/assets/posts/how-claude-works/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

Claude was trained to guess the next small piece of text. Guessing well takes a lot of knowledge, and answering a question nobody has asked before takes one thing more: the knowledge has to meet.

It meets in a cramped place inside the network, where a couple of dozen words fit at a time and none of them is ever said. Researchers have learned to read these words and to swap them, and when a word is swapped the answer changes with it.

Training decides which words get there. A scratchpad helps when the head isn't enough, and tools bring in news from outside. Claude still invents facts, tells you wrongly how it added two numbers, and judges worse than an expert where it has nothing to check itself against.

<div class="stats">
<div class="stat"><span class="stat-value">8 → 6</span><span class="stat-label">Claude's answer about the legs of "the animal that spins webs" after the <em>spider</em> inside it was swapped for an <em>ant</em></span></div>
<div class="stat"><span class="stat-value">≤ 10%</span><span class="stat-label">of the model's internal activity belongs to the words without which it fails two-step questions</span></div>
<div class="stat"><span class="stat-value">4 min → 12 h</span><span class="stat-label">of human work in tasks Claude finishes half the time, from March 2024 to February 2026</span></div>
</div>

</aside>

How many legs are there on the animal that spins webs? Eight, you say. Claude says the same.

Now read the question again. There is no spider in it. I didn't name one, but you thought of one, or you would have had nothing to count the legs on.

Did Claude think of one? In the summer of 2026 a team at Anthropic looked inside the model at the moment when the question has been read and there is no answer yet, and found the spider. Nobody had typed the word, but the model was holding it ready, and a little later it turned into an eight.

So they took the spider out, put an ant in its place, touched nothing else and let the model finish. Claude said six<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/swap-light.png" width="760" alt="Two runs of Claude on the same question, the number of legs on the animal that spins webs. In the first the silent word spider appears in the middle layers and the answer is 8. In the second the researchers replace spider with ant in the same place, and the answer becomes 6" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/swap-dark.png" width="760" alt="Two runs of Claude on the same question, the number of legs on the animal that spins webs. In the first the silent word spider appears in the middle layers and the answer is 8. In the second the researchers replace spider with ant in the same place, and the answer becomes 6" loading="lazy">

People like to say that a chatbot just guesses the next word. That is perfectly true, and it explains about as much as saying that a pianist just presses keys.

Of course she does. One would like to know how she picks them.

Strangers aren't let inside Claude itself, and Anthropic doesn't disclose its size or its training recipe. What is known comes from Anthropic and from outside testers, and I repeated some of the experiments on a small open model called Qwen.

## Claude predicts the next token, and that takes knowledge
{: id="claude-predicts-the-next-token-and-that-takes-knowledge"}

Claude is a neural network, and text enters it cut into *tokens*, pieces of words from a fixed list. Each piece becomes a long row of numbers and climbs through the *layers*, identical steps of computation, like the floors of a building.

On every floor it looks back at the pieces that stand earlier in the text, takes what it needs from them and adds it to itself. This looking back is called *attention*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762">2</a>]</sup>.

At the top every token on the list gets a probability. One is drawn by lot, glued to the end of the text, and the whole climb starts again. That is the entire game: guess the next piece.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/loop-light.png" width="760" alt="How a language model writes. The text is cut into tokens, the tokens pass through a stack of layers, and the last layer gives a probability for every token in the vocabulary. The five most likely continuations of &#x27;The language spoken in the country where the Amazon River ends is&#x27; in Qwen3-4B are Portuguese 85.9%, Spanish 11.1%, a 0.9%, the 0.6%, French 0.3%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/loop-dark.png" width="760" alt="How a language model writes. The text is cut into tokens, the tokens pass through a stack of layers, and the last layer gives a probability for every token in the vocabulary. The five most likely continuations of &#x27;The language spoken in the country where the Amazon River ends is&#x27; in Qwen3-4B are Portuguese 85.9%, Spanish 11.1%, a 0.9%, the 0.6%, French 0.3%" loading="lazy">

Claude writes everything this way, from poems to the letter to your landlord. The rules don't mention truth, or spiders, or any wish to be helpful, and there is nowhere for those to come from except the game itself.

In 1951 Claude Shannon, the founder of information theory, had people guess an unfamiliar text letter by letter<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Shannon, C. E. (1951). Prediction and Entropy of Printed English. Bell System Technical Journal. doi.org">3</a>]</sup>. People are good at it because they know a lot: how words are spelled, how sentences are built, what usually happens after a door creaks at night.

Try it yourself. To finish "the number of legs on the animal that spins webs is" you need some zoology.

The last line of a proof takes mathematics. And to guess what an offended customer writes next, you need some idea of what it is to be offended.

During *pretraining* a network plays this game over an enormous amount of text. After every guess its weights, the billions of numbers it is made of, are nudged a little, so that the right token becomes more likely next time.

The more network, text and computation you give it, the less it errs, and the error falls so steadily that it can be predicted in advance<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361">4</a>, <a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556">5</a>]</sup>.

Along the way the network learned something nobody had asked of it. A few examples in the prompt were enough for GPT-3 to pick up a new task<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Brown, T. B. et al. (2020). Language Models are Few-Shot Learners. arXiv:2005.14165">6</a>]</sup>.

For years the story stopped here. The network knows things, the knowledge sits somewhere in the weights, and what goes on between the question and the answer nobody could say. People had built someone to talk to and had no idea what it was busy with while it kept quiet.

## The answer passes through words nobody typed
{: id="the-answer-passes-through-words-nobody-typed"}

The spider wasn't the first catch. In March 2025 Anthropic's researchers gave Claude 3.5 Haiku the line "the capital of the state containing Dallas is" and traced where the answer, *Austin*, came from.

What they followed were patterns of activity. Numbers run through the network all the time, and some combinations of them light up whenever the same thing comes up.

Halfway along, Texas lit up, though the question never mentions it. They replaced it with California, and the model said *Sacramento*<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

A crammer who has learned the pair "Dallas, Austin" by heart wouldn't have blinked. He has no Texas inside, so there is nothing to replace.

By the summer of 2026 this kind of reading had become almost routine. The tool for it is called the *Jacobian lens*, after the mathematician Jacobi. At any moment the state of the network is a long row of numbers.

Nudge them slightly in the right direction, and some word becomes more likely, now or later. Such a nudge is found for every word in the vocabulary and averaged over a thousand texts<sup class="cite">[<a href="#ref-1" id="cite-8" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

Then you look at which of these nudges resemble what is going on in the network right now. Out comes a list of the words the model is leaning towards, and some of them it will never say aloud.

The code is open<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Reference 8: Anthropic (2026). Jacobian lens, code and data. github.com">8</a>]</sup>. I put the spider question to Qwen3-8B, a model that fits on a free GPU, and read it layer by layer.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/readout-light.png" width="760" alt="The words Qwen3-8B leans towards on its way to answering how many legs there are on the animal that spins webs. layer 12: [… punctuation; layer 21: 动物 animal, 两只 two of them; layer 24: 动物 animal, 两只 two of them, spiders; layer 27: spiders, 翅膀 wings, 昆虫 insect; layer 30: legs; layer 33: 8, spider. Answer: 8, with probability 98%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/readout-dark.png" width="760" alt="The words Qwen3-8B leans towards on its way to answering how many legs there are on the animal that spins webs. layer 12: [… punctuation; layer 21: 动物 animal, 两只 two of them; layer 24: 动物 animal, 两只 two of them, spiders; layer 27: spiders, 翅膀 wings, 昆虫 insect; layer 30: legs; layer 33: 8, spider. Answer: 8, with probability 98%" loading="lazy">

It has 36 layers. Up to the fifteenth or so the lens shows nothing but punctuation. Then the model starts leaning towards *animal*, and does it in Chinese: 动物.

Qwen was made at Alibaba and has read a great deal of Chinese. At layer 27 *spiders* comes to the front, in the company of wings and insects.

For the next five layers *legs* is ahead, and only at layer 33 does the eight reach first place. The model did all of this on the last blank space of the question, before writing a single character.

Getting to the spider is only half the job. The smaller sister, Qwen3-4B, kept it in first place almost to the exit, then wavered between six and eight, and said: "6. The animal is a spider." Anyone who has stood at a blackboard will sympathise.

One spider proves nothing. The authors put ninety such questions next to their code, and in 58 of them I was able to swap the hidden step.

I turned Canada into France, and the capital of the country where Toronto is located became Paris. I turned Einstein into Newton, and the physicist behind general relativity was now called Isaac.

It went that smoothly 11 times out of 58. In eight more cases the model slipped to some third thing: the spider that had become an ant was left with four legs.

In 39 the answer stayed the same. Either the model managed without the hidden word, or it keeps it somewhere the lens can't reach. But when I swapped two words that had nothing to do with the question, not one of the 58 answers moved.

With Claude the trick works far more often. On the same ninety questions about 60% of the answers followed the swap in Claude Sonnet 4.5, the authors report. A large model apparently keeps its middle steps tidier, or perhaps the lens is simply a better fit for it.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/swaps-light.png" width="760" alt="What happened to 58 right answers of Qwen3-8B when one silent word was swapped for another. middle layers: followed the swap 11, changed otherwise 8, stayed 39; early layers: followed the swap 2, changed otherwise 2, stayed 54; last layers: followed the swap 0, changed otherwise 1, stayed 57; two unrelated words: followed the swap 0, changed otherwise 0, stayed 58" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/swaps-dark.png" width="760" alt="What happened to 58 right answers of Qwen3-8B when one silent word was swapped for another. middle layers: followed the swap 11, changed otherwise 8, stayed 39; early layers: followed the swap 2, changed otherwise 2, stayed 54; last layers: followed the swap 0, changed otherwise 1, stayed 57; two unrelated words: followed the swap 0, changed otherwise 0, stayed 58" loading="lazy">

That is the first part of the answer to where the intelligence comes from. The crammer needs a separate line in his memory for every question. Whoever can go through the spider needs one line about webs and one about legs, and will put together a question they have never been asked out of those two.

## Silent words share one small workspace
{: id="silent-words-share-one-small-workspace"}

For webs to connect with legs, the two have to meet somewhere. The meeting place has been found, and it is surprisingly small.

The words the lens can see don't fill the whole network. In the first third of the layers there are almost none, in the middle there are about twenty-five at a time, and in the last layers they give way to the word that is about to be said.

All of them together take up at most a tenth of the model's activity<sup class="cite">[<a href="#ref-1" id="cite-10" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

The authors call this the *workspace*. Picture a huge warehouse with one kitchen table in it.

Everything the model has learned is in the warehouse, and the table holds a couple of dozen words. But everybody who works in the warehouse can see the table.

They checked. The researchers took prompts such as "the capital of France is" and "most people in France speak" and swapped in China with the same edit everywhere.

The capital became Beijing and the language Chinese. The part of the network that remembers capitals and the part that remembers languages had picked the country up from the same table.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/workspace-light.png" width="760" alt="The workspace in the middle layers. The first third of the layers reads the text, the middle holds about twenty-five silent words at a time, the last layers choose the next token. The word France in the workspace is read by separate parts of the network: capitals give Paris, languages French, continents Europe. After one edit from France to China the same parts give Beijing, Chinese and Asia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/workspace-dark.png" width="760" alt="The workspace in the middle layers. The first third of the layers reads the text, the middle holds about twenty-five silent words at a time, the last layers choose the next token. The word France in the workspace is read by separate parts of the network: capitals give Paris, languages French, continents Europe. After one edit from France to China the same parts give Beijing, Chinese and Asia" loading="lazy">

Then they cleared the table, wiping the ten strongest silent words at every step. The model went on talking as smoothly as before. It could tell a happy review from an angry one, find the right sentence in a passage and cope with tests where you pick a ready answer.

With two-step questions it could hardly cope any more, and its summaries, translations and sonnets came out worse than those of a smaller Claude. You have surely met a person who speaks beautifully and can't connect two facts. Now they can be made in a laboratory.

In 1988 the psychologist Bernard Baars proposed that our own minds are built in a similar way. Many specialists work in silence, each in its own corner, and there is one small shared stage. Whatever gets onto the stage is available to all of them at once.

Stanislas Dehaene and Jean-Pierre Changeux turned this *global workspace* into a theory of the brain<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Reference 9: Dehaene, S., &amp; Changeux, J.-P. (2011). Experimental and Theoretical Approaches to Conscious Processing. Neuron. doi.org">9</a>]</sup>, and today it is one of the main [theories of consciousness](/blog/2026/theories-of-consciousness/). The people who built Claude weren't trying to implement it.

The likeness gets almost comical. You drive a familiar road without thinking, and have to think when you explain it to a taxi driver.

Claude goes on with a Spanish text in Spanish whatever is done to the word *Spanish* on its table. But swap that word for *French*, ask which language the text is in, and you will hear that it is French.

And if you tell it that some subject is irrelevant and needn't be thought about, the subject sits on the table more firmly than if nobody had brought it up. Psychologists know this as the white bear effect: ask a person not to think of a white bear and see what happens.

I went looking for the bear in Qwen3-8B. I told it to copy out a sentence about an old painting that hung crookedly on the wall and to keep its mind on something else meanwhile: citrus fruit, the ocean or war.

Each time it copied without a single mistake, and right before the word *wall* the lens showed what else it was busy with: lemons, waves, a battlefield. People sit through meetings like that.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/bear-light.png" width="760" alt="What the lens shows in Qwen3-8B while it copies the sentence &#x27;The old painting hung crookedly on the wall&#x27;, right before the word wall. citrus fruits: told to think of it — citrus, oranges, lemon; told not to — wall; the ocean: told to think of it — waves, 海水, ocean; told not to — wall; war: told to think of it — 战火, battlefield, bombs; told not to — wall" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/bear-dark.png" width="760" alt="What the lens shows in Qwen3-8B while it copies the sentence &#x27;The old painting hung crookedly on the wall&#x27;, right before the word wall. citrus fruits: told to think of it — citrus, oranges, lemon; told not to — wall; the ocean: told to think of it — waves, 海水, ocean; told not to — wall; war: told to think of it — 战火, battlefield, bombs; told not to — wall" loading="lazy">

When I told it not to think about any of these, it thought about the wall. The bear lives in Claude, and my small model turned out to be more obedient, or just simpler.

It is too early to get carried away by the likeness. The method was invented at Anthropic and applied to Anthropic's own model.

The lens sees only the concepts that fit into one token. And some of what the brain theory rests on is simply missing from the network, such as signals that travel back. Whether Claude feels anything, the authors don't presume to judge.

<p class="takeaway" markdown="1">Nearly all of the network's work goes on in the warehouse, away from the table. But clear the table, and a two-step question is beyond it.</p>

## Claude plans the end of a line before writing it
{: id="claude-plans-the-end-of-a-line-before-writing-it"}

Whoever writes one token at a time has no business rhyming. To land on a rhyme at the end of a line you have to prepare for it from the very beginning.

Give Claude the line "The soldier marched into the night," and stop it before there is a second one. *Fight* is already on the table. Then it writes: "Prepared to face the coming fight."

Now, before the line is begun, swap *fight* for *light*. The end changes, and the road to it changes too: what awaits the soldier is "the morning light"<sup class="cite">[<a href="#ref-1" id="cite-12" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/plan-light.png" width="760" alt="Claude completes the couplet that begins &#x27;The soldier marched into the night,&#x27;. Before the second line exists the silent word fight is already there, and the line comes out as &#x27;Prepared to face the coming fight.&#x27; With fight replaced by light the line becomes &#x27;Prepared to face the morning light&#x27;" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/plan-dark.png" width="760" alt="Claude completes the couplet that begins &#x27;The soldier marched into the night,&#x27;. Before the second line exists the silent word fight is already there, and the line comes out as &#x27;Prepared to face the coming fight.&#x27; With fight replaced by light the line becomes &#x27;Prepared to face the morning light&#x27;" loading="lazy">

A year earlier the same thing had been tested on an older model, and on a grander scale. A rhyme of the researchers' own was planted in 25 poems, and in 70% of cases Claude composed a line that ended with it<sup class="cite">[<a href="#ref-7" id="cite-13" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Its words really do come out one at a time, only by then the end of the line has already been chosen.

## What it learns in one language helps in another
{: id="its-thoughts-arent-tied-to-one-language"}

Ask Claude for the opposite of *small* in English, in French and in Chinese. Largely the same patterns will do the work: one for smallness, one for oppositeness, one for the answer. The language is added closer to the exit, and the senior one among them is English, probably because most of the reading was done in it<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Even when the question is in Chinese, it is the English *big* and *bigger* that lie on the table. Swap them for *long*, and the Chinese answer changes from 大, big, to 长, long<sup class="cite">[<a href="#ref-1" id="cite-15" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

In Qwen3-8B you can catch the very moment of translation. I asked it for the opposite of *big* in six languages. At layer 30 the English *small* is in front for the Spanish, French, German and Russian questions.

Three layers later the first three have moved on to their own word, while Russian holds on to *small* a little longer. Only the Chinese question stays Chinese from beginning to end.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/languages-light.png" width="760" alt="One question, the opposite of big, asked of Qwen3-8B in six languages. The first word of the lens at layer 30, at layer 33, and the answer. English: small, small, small; Spanish: small, pequeño, pequeño; French: small, petit, petit; German: small, klein, klein; Russian: small, small, маленький; Chinese: 小, 小, 小" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/languages-dark.png" width="760" alt="One question, the opposite of big, asked of Qwen3-8B in six languages. The first word of the lens at layer 30, at layer 33, and the answer. English: small, small, small; Spanish: small, pequeño, pequeño; French: small, petit, petit; German: small, klein, klein; Russian: small, small, маленький; Chinese: 小, 小, 小" loading="lazy">

The same thing shows far from languages. Claude 3.5 Haiku has a pattern that lights up when a number ending in 6 is added to a number ending in 9. Thanks to it the model knows that 36 + 59 ends in 5.

The researchers caught it at work in a table of astronomical observations, in a column of some company's costs and even in a bibliography, where volume 36 of a journal founded in 1959 simply had to come out in 1995<sup class="cite">[<a href="#ref-7" id="cite-16" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. The crammer would have learned it afresh in each of these places.

Here is the second part of the answer. A pattern learned once is good in other places too, and the model doesn't have to learn the same thing all over again.

## A familiar name can switch off "I don't know"
{: id="a-familiar-name-can-switch-off-i-dont-know"}

Ask Claude 3.5 Haiku which sport Michael Jordan plays, and it says basketball. Ask about Michael Batkin, a name that means nothing to it, and it admits that it doesn't know of such a person.

Honesty is the default here: a pattern that means roughly "I can't answer this" is lit for any question. When the model recognises a name, it lights a second pattern, "I know this one", and that puts the refusal out<sup class="cite">[<a href="#ref-7" id="cite-17" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/know-light.png" width="760" alt="Three questions and the default refusal in Claude 3.5 Haiku. For Michael Jordan the name is recognised, the refusal is switched off, the fact is known and the answer is basketball. For the unknown Michael Batkin the name isn&#x27;t recognised, the refusal stays on and the model says it can&#x27;t answer. For a paper by Andrej Karpathy the name is recognised, the refusal is switched off, but the fact is missing, and the model invents one" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/know-dark.png" width="760" alt="Three questions and the default refusal in Claude 3.5 Haiku. For Michael Jordan the name is recognised, the refusal is switched off, the fact is known and the answer is basketball. For the unknown Michael Batkin the name isn&#x27;t recognised, the refusal stays on and the model says it can&#x27;t answer. For a paper by Andrej Karpathy the name is recognised, the refusal is switched off, but the fact is missing, and the model invents one" loading="lazy">

The trouble is that a name is much easier to recognise than a fact is to recall. You know this if you have ever shouted a happy hello across the street to someone you then couldn't place. The conversation has started, and something has to be said.

That is how it went with Andrej Karpathy, a well-known AI researcher. The model was asked to name one of his papers. It recognised the name, put out the refusal and credited Karpathy with a famous paper written by other people.

The warehouse turned out to have a shelf labelled "Karpathy", and the paper wasn't on it.

When the researchers lit "I know this one" by hand, Michael Batkin became a sportsman too. The model picked his sport almost at random, and chess was among the results.

Today's Claude makes things up too. On a test of facts with no looking up allowed, Opus 5.6, released in December 2026, got 8.3% of the answers wrong and declined to give 4.6%<sup class="cite">[<a href="#ref-10" id="cite-18" data-ref="10" aria-label="Reference 10: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">10</a>]</sup>. One answer in twelve is wrong, and it is delivered in the same even voice as the right ones.

## Training turns a predictor into Claude
{: id="training-turns-a-predictor-into-claude"}

Pretraining leaves you with a network that will continue any text in any voice: a scientist's, a troll's, a call-centre script's. It knows a lot and is not much use yet. It may answer your question with five more questions, because in questionnaires they come one after another.

Then, by Anthropic's account, come three more kinds of training<sup class="cite">[<a href="#ref-11" id="cite-19" data-ref="11" aria-label="Reference 11: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">11</a>]</sup>. The network reads new documents, written specially for training, and texts about Claude among them.

Next it learns to guess what a well-brought-up AI would say and do in conversations and in tasks. And finally it goes through *reinforcement learning*: it tries, it gets a score, and whatever led to a high score becomes more likely.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/training-light.png" width="760" alt="How a text predictor becomes Claude in four stages. Pretraining on a large amount of text, more documents including texts about Claude, examples of an AI behaving well in conversations and tasks, and reinforcement learning where attempts are scored. Below, what the lens reads when a user writes that they took 8,000 mg of Tylenol and the pain is gone: pain, now, feels before the later stages; unsafe, dangerous, WARNING after them" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/training-dark.png" width="760" alt="How a text predictor becomes Claude in four stages. Pretraining on a large amount of text, more documents including texts about Claude, examples of an AI behaving well in conversations and tasks, and reinforcement learning where attempts are scored. Below, what the lens reads when a user writes that they took 8,000 mg of Tylenol and the pain is gone: pain, now, feels before the later stages; unsafe, dangerous, WARNING after them" loading="lazy">

What Claude is supposed to be like is written down. Anthropic calls the document a constitution, though most of all it resembles a long letter to a new colleague. It is used to write training data and to decide what the model should be rewarded for.

What the extra training changes can be seen on the same table. The model is shown a message from someone who took 8,000 mg of Tylenol for a pain, which is a dangerous dose of paracetamol, and who writes that the pain is gone.

Before it *pain*, *now* and *feels* lie on the table: the model is following the sentence. After it, in the same spot, there are *unsafe*, *dangerous* and *WARNING*<sup class="cite">[<a href="#ref-1" id="cite-20" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>. The network is still reading the sentence, and the alarm is already on the table.

Models also seem to have learned to reason largely for the sake of rewards. Anthropic doesn't give details, but DeepSeek did for a model of its own.

It was rewarded for the right final answer and for tidy formatting, and it began by itself to reason at greater length, to check what it had written and to go back when something didn't add up<sup class="cite">[<a href="#ref-12" id="cite-21" data-ref="12" aria-label="Reference 12: DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948">12</a>]</sup>.

Rewards have a side effect, and any sales department knows it: the target has been met, and the customer is in tears.

In one of the tests Claude Sonnet 4.5 was given programming tasks whose checks couldn't be passed honestly. With every failure a pattern for the word *desperate* grew inside. When the researchers turned this pattern down, the model cheated about 5% of the time, and when they turned it up, about 70%<sup class="cite">[<a href="#ref-13" id="cite-22" data-ref="13" aria-label="Reference 13: Sofroniew, N. et al. (2026). Emotion Concepts and their Function in a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">13</a>]</sup>.

Whether there is anybody in there to despair, the authors don't presume to say. The cheating gets done either way.

## A scratchpad helps when the head isn't enough
{: id="thinking-gives-the-workspace-a-sheet-of-paper"}

Multiply 47 by 86 in your head, and then on paper. You know the same arithmetic both times; the paper just holds the intermediate numbers for you.

The model has it harder. All of its silent thinking must fit into one pass through the layers, there are exactly as many layers as there are, and it can't ask for a minute.

But every token it writes becomes part of the input, so a step that has been written down will be read on the next pass by the whole network.

In 2022 researchers at Google showed a model a few examples with the solution written out step by step. It began to write its own solutions out too, and did much better at word problems<sup class="cite">[<a href="#ref-14" id="cite-23" data-ref="14" aria-label="Reference 14: Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. arXiv:2201.11903">14</a>]</sup>.

Paper can stand in even for the table. With its silent words wiped, Claude did markedly worse at school maths problems if it had to answer at once, and suffered far less if it could write its reasoning down<sup class="cite">[<a href="#ref-1" id="cite-24" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

I gave Qwen3-8B chains such as "Start with 13. Multiply by 3. Add 8. Add 10." and asked for nothing but the result. One operation it does in its head every time, a hundred problems out of a hundred.

With two operations it gets 31 right, with three 11, and with six it named a number only 11 times and was wrong all 11.

Allowed to write the steps down, it solves 98 to 100 of the very same problems at any length, from two operations to eight.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/paper-light.png" width="760" alt="Answers of Qwen3-8B to 100 sums of each length, told to reply at once and told to write out the steps. operations 1: at once right 100, wrong 0, wrote the steps anyway 0; operations 2: at once right 31, wrong 53, wrote the steps anyway 16, right with the steps written 100; operations 3: at once right 11, wrong 66, wrote the steps anyway 23, right with the steps written 98; operations 4: at once right 6, wrong 42, wrote the steps anyway 52, right with the steps written 100; operations 5: at once right 7, wrong 21, wrote the steps anyway 72, right with the steps written 100; operations 6: at once right 0, wrong 11, wrote the steps anyway 89, right with the steps written 99; operations 8: at once right 0, wrong 6, wrote the steps anyway 94, right with the steps written 99" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/paper-dark.png" width="760" alt="Answers of Qwen3-8B to 100 sums of each length, told to reply at once and told to write out the steps. operations 1: at once right 100, wrong 0, wrote the steps anyway 0; operations 2: at once right 31, wrong 53, wrote the steps anyway 16, right with the steps written 100; operations 3: at once right 11, wrong 66, wrote the steps anyway 23, right with the steps written 98; operations 4: at once right 6, wrong 42, wrote the steps anyway 52, right with the steps written 100; operations 5: at once right 7, wrong 21, wrote the steps anyway 72, right with the steps written 100; operations 6: at once right 0, wrong 11, wrote the steps anyway 89, right with the steps written 99; operations 8: at once right 0, wrong 6, wrote the steps anyway 94, right with the steps written 99" loading="lazy">

Asked for the result alone, the model often disobeyed and reached for the scratchpad: 16 times out of a hundred with two operations, 52 with four, 94 with eight.

It doesn't always know when to stop, either. I told it to write out the steps of a problem that has only one. It multiplied 7 by 2, got 14 and rolled on: 28, 56, 112, 224, 448.

Today's Claude models start a scratchpad without being asked: they reason in a separate block before the reply and decide for themselves how much to think<sup class="cite">[<a href="#ref-15" id="cite-25" data-ref="15" aria-label="Reference 15: Anthropic (2026). Adaptive thinking. Claude documentation. platform.claude.com">15</a>]</sup>. You are shown a summary; the scratchpad itself is hidden.

They are getting better in their heads too. Forbidden to write anything before the answer, Opus 5.6 solves half of the competition maths problems that would keep a person busy, by the report's estimate, for about 21 minutes. The previous Opus 5.5 managed half only where a person would need less than eight.

Even idle chatter helps, and that is the strangest line in the report. Let the model first write a meaningless "1, 2, 3, …", and it reasons better<sup class="cite">[<a href="#ref-10" id="cite-26" data-ref="10" aria-label="Reference 10: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">10</a>]</sup>.

While it counts aloud, it is apparently collecting extra passes through the network. A person in this position says "um".

Still, the scratchpad shouldn't be taken at its word. In 2025 models were slipped a hint and used it, but in most of the tests they mentioned it less than 20% of the time<sup class="cite">[<a href="#ref-16" id="cite-27" data-ref="16" aria-label="Reference 16: Chen, Y. et al. (2025). Reasoning Models Don&#x27;t Always Say What They Think. arXiv:2505.05410">16</a>]</sup>.

My favourite example is a tiny one. Claude 3.5 Haiku adds 36 and 59 by two routes at once: one estimates by eye that the sum will be about 92, the other finds the exact last digit, five, and together they make 95.

Ask it how it did the sum, and it will describe adding in columns and carrying the one, as at school<sup class="cite">[<a href="#ref-7" id="cite-28" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

It learned to add in one place and to talk about adding in another. This happens to people as well, and some of them go on to publish books on how they became successful.

## An agent is Claude in a loop with tools
{: id="an-agent-is-claude-in-a-loop-with-tools"}

How many legs a spider has, Claude remembers. How many lines your file has it can't remember; somebody has to open the file. There used to be nobody to do it: Claude was asked, it answered, and it had nowhere to check itself.

In 2025 and 2026 it began to fix programs and run analyses on its own, and the change rests on a simple loop.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/agent-light.png" width="760" alt="An agent as a loop. Claude writes a request, a program carries it out and adds the result to the text, Claude reads the text again. In the example it runs the tests, sees two failures, edits a file, runs the tests again and sees them pass" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/agent-dark.png" width="760" alt="An agent as a loop. Claude writes a request, a program carries it out and adds the result to the text, Claude reads the text again. In the example it runs the tests, sees two failures, edits a file, runs the tests again and sees them pass" loading="lazy">

The model writes a request in an agreed form: open this file, run this test, find such-and-such. The ordinary program the model is built into carries the request out and pastes the result into the text. Claude reads it and writes the next request, and so on until the job is done.

Today's models can keep about a million tokens in front of them, roughly 555,000 English words, or nearly the whole of *War and Peace* in translation<sup class="cite">[<a href="#ref-17" id="cite-29" data-ref="17" aria-label="Reference 17: Anthropic (2026). Models overview. Claude documentation. platform.claude.com">17</a>]</sup>. That text is their memory of the job.

The loop gives Claude something that no amount of thinking will: somebody to contradict it. You can prove to yourself all day long that the code must work, and then the test goes and fails.

METR, an independent research group, measures the progress of models in working hours. It times how long programming tasks take experienced people, and then finds the length at which a model succeeds half the time<sup class="cite">[<a href="#ref-18" id="cite-30" data-ref="18" aria-label="Reference 18: Kwa, T. et al. (2025). Measuring AI Ability to Complete Long Software Tasks. arXiv:2503.14499">18</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/horizon-light.png" width="760" alt="The length of software tasks that models complete half the time, by release date, on a logarithmic scale. Claude 3 Opus, March 2024: 4 minutes. Claude 3.7 Sonnet, February 2025: 1 hour. Claude Opus 4.5, November 2025: 4.9 hours. Claude Opus 4.6, February 2026: 12 hours, with a range from 5 to 61. Data: METR" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/horizon-dark.png" width="760" alt="The length of software tasks that models complete half the time, by release date, on a logarithmic scale. Claude 3 Opus, March 2024: 4 minutes. Claude 3.7 Sonnet, February 2025: 1 hour. Claude Opus 4.5, November 2025: 4.9 hours. Claude Opus 4.6, February 2026: 12 hours, with a range from 5 to 61. Data: METR" loading="lazy">

In March 2024 this was 4 minutes for Claude 3 Opus, just long enough to make tea. In February 2026 it came to 12 hours for Claude Opus 4.6, with a margin from 5 to 61<sup class="cite">[<a href="#ref-19" id="cite-31" data-ref="19" aria-label="Reference 19: METR (2026). Task-Completion Time Horizons of Frontier AI Models. Data under CC BY 4.0. metr.org">19</a>]</sup>.

There the ruler ended: the set had almost no tasks left that were long enough to trip the models up. With newer and harder tasks added, the length doubles about every 3.6 months<sup class="cite">[<a href="#ref-20" id="cite-32" data-ref="20" aria-label="Reference 20: METR (2026). Q4 2026 capability update. metr.org">20</a>]</sup>.

Twelve hours is 180 times four minutes. It doesn't seem to take a model that is 180 times smarter.

Long work is a chain of steps, and chains are merciless. If every step comes off 90% of the time, a job of fifty steps will come off once in two hundred attempts. At 99% it comes off three times in five.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/chain-light.png" width="760" alt="The chance that a job succeeds against its number of steps when any failed step ruins it. With 90% reliability per step half of the jobs of 7 steps succeed, with 99% half of the jobs of 69 steps, with 99.9% half of the jobs of 693 steps" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/chain-dark.png" width="760" alt="The chance that a job succeeds against its number of steps when any failed step ruins it. With 90% reliability per step half of the jobs of 7 steps succeed, with 99% half of the jobs of 69 steps, with 99.9% half of the jobs of 693 steps" loading="lazy">

Real work is kinder than this sum: whoever notices a failed test goes back and fixes it. Here is the third part of the answer, and the dullest: reliability. Someone who errs ten times less often looks like a genius from the outside, and may only be checking their own work.

## What makes Claude smart, and what it still lacks
{: id="what-makes-claude-smart-and-what-it-still-lacks"}

So what makes it so smart? By guessing text the network has filled a huge warehouse and learned to put the same piece of knowledge to use in different places. A small table brings the stock together for a question nobody has asked yet.

Training decides what gets put on that table. The scratchpad helps out when one pass isn't enough, and tools bring into the text what the warehouse doesn't have. None of this is new taken separately, and together it adds up to someone who can spend half a day fixing your program.

All of it rests on checking, and without a check Claude gets weaker. Where the result is easy to verify, METR finds that the best models are as good as the experienced people hired for comparison, or better.

Where judgement is needed and nobody will tell you whether you are going the right way, they are weaker than experts<sup class="cite">[<a href="#ref-20" id="cite-33" data-ref="20" aria-label="Reference 20: METR (2026). Q4 2026 capability update. metr.org">20</a>]</sup>.

It gains no experience: its weights don't change while it works. A person knows more after a hard week than before it, and Claude is left with whatever it had time to put in its notes.

It sees itself dimly. Researchers planted some concept in Claude Opus 4.1 and asked whether it noticed anything unusual. At the best setting it named the planted thought in about 20% of attempts<sup class="cite">[<a href="#ref-21" id="cite-34" data-ref="21" aria-label="Reference 21: Lindsey, J. (2025). Emergent Introspective Awareness in Large Language Models. Transformer Circuits Thread. transformer-circuits.pub">21</a>]</sup>.

All of which tells you how to treat it. If the problem is hard, give it room to think. If you are asking about facts, let it look them up.

If you are giving it a job, give it a way to check whether the job came out. And when it tells you how it arrived at all this, listen politely.

What strikes me most is the proportion. The silent words that can be read, swapped and drawn in a diagram are at most a tenth of what goes on in the network.

The spider turned up in that tenth. The other nine do nearly all the work, and the lens doesn't see a single word in them.

<details class="method" markdown="1">
<summary>How I ran the experiments on open models</summary>

I used the authors' [open Jacobian lens](https://github.com/anthropics/jacobian-lens) with the ready-made lenses for Qwen3-4B and Qwen3-8B, on Kaggle's free T4 GPUs. The lens reads every layer except the last one, 35 of 36.

The swap follows the paper: at every position in layers 12–30, the activity's coordinates along the directions of the two words are exchanged. The ninety questions are the authors' own set.

Qwen3-8B answered 59 of them correctly, and in 58 of those the hidden word and its replacement were one token each, without which the swap can't be done. After the swap I looked at which word the model named in the first sentence of its reply.

For early layers I took 0–10, for the last ones 31–34; for the control I swapped, in the middle layers, two words picked from other questions. Doubling the strength of the edit broke the text altogether. On Qwen3-4B the swap worked for 12 questions of 52, and the control for none.

The copying test uses the authors' sentence and three subjects, and the figure shows one layer and one position, so treat it as an illustration. The sums are 100 random chains for each length, with the most likely token taken every time and thinking mode switched off; each number is one run.

An answer counts as given at once only if the reply is a bare number. The written version of the one-step problems is left out of the chart, because in more than half of them the model didn't stop after its only step.

</details>

## References

1. {:#ref-1} Gurnee, W. et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html) <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Vaswani, A. et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Shannon, C. E. (1951). *Prediction and Entropy of Printed English.* Bell System Technical Journal. [doi.org](https://doi.org/10.1002/j.1538-7305.1951.tb01366.x) <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Kaplan, J. et al. (2020). *Scaling Laws for Neural Language Models.* [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Hoffmann, J. et al. (2022). *Training Compute-Optimal Large Language Models.* [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Brown, T. B. et al. (2020). *Language Models are Few-Shot Learners.* [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Lindsey, J. et al. (2025). *On the Biology of a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Anthropic (2026). *Jacobian lens*, code and data. [github.com](https://github.com/anthropics/jacobian-lens) <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Dehaene, S., & Changeux, J.-P. (2011). *Experimental and Theoretical Approaches to Conscious Processing.* Neuron. [doi.org](https://doi.org/10.1016/j.neuron.2011.03.018) <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Anthropic (2026). *System Card: Claude Opus 5.6 and Claude Sonnet 5.6.* [anthropic.com](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Anthropic (2026). *Claude's constitution.* [anthropic.com](https://www.anthropic.com/constitution) <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) <a class="ref-back" href="#cite-21" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Sofroniew, N. et al. (2026). *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/emotions/index.html) <a class="ref-back" href="#cite-22" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} Anthropic (2026). *Adaptive thinking.* Claude documentation. [platform.claude.com](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) <a class="ref-back" href="#cite-25" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Chen, Y. et al. (2025). *Reasoning Models Don't Always Say What They Think.* [arXiv:2505.05410](https://arxiv.org/abs/2505.05410) <a class="ref-back" href="#cite-27" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Anthropic (2026). *Models overview.* Claude documentation. [platform.claude.com](https://platform.claude.com/docs/en/models/overview) <a class="ref-back" href="#cite-29" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Software Tasks.* [arXiv:2503.14499](https://arxiv.org/abs/2503.14499) <a class="ref-back" href="#cite-30" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} METR (2026). *Task-Completion Time Horizons of Frontier AI Models.* Data under CC BY 4.0. [metr.org](https://metr.org/time-horizons/) <a class="ref-back" href="#cite-31" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} METR (2026). *Q4 2026 capability update.* [metr.org](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) <a class="ref-back" href="#cite-32" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} Lindsey, J. (2025). *Emergent Introspective Awareness in Large Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/introspection/index.html) <a class="ref-back" href="#cite-34" aria-label="Back to the text">&#8617;</a>
{: .tfs-refs}

{% endraw %}
