---
layout: post
title: "How Claude works and why it is so smart"
date: 2026-12-30 00:00:00
last_updated: 2026-12-30
description: "Researchers opened Claude between a question and its answer, found a word nobody had typed and swapped it for another. What that experiment and a dozen like it say about how the model plans, thinks, remembers and works for hours"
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

Claude is trained to continue text one small piece at a time, and doing that well forces it to work out what the text is about. Inside, the answer goes through steps the model never writes down. Researchers can now read some of those steps as words, swap one for another and watch the answer change.

The steps share a small workspace that holds a couple of dozen words at a time, and any later part of the network can use what is there. Training then turns the text predictor into a character with a job, written-out thinking gives the small workspace a sheet of paper, and tools let it act and check itself for hours.

It still invents facts, misreports its own methods and judges worse than an expert where nothing tells it whether it is right.

<div class="stats">
<div class="stat"><span class="stat-value">8 → 6</span><span class="stat-label">Claude's answer about the legs of "the animal that spins webs" after its silent *spider* was swapped for *ant*</span></div>
<div class="stat"><span class="stat-value">≤ 10%</span><span class="stat-label">of the model's internal activity belongs to the workspace that its reasoning depends on</span></div>
<div class="stat"><span class="stat-value">4 min → 12 h</span><span class="stat-label">of human work in tasks Claude finishes half the time, from March 2024 to February 2026</span></div>
</div>

</aside>

Ask a language model how many legs there are on the animal that spins webs, and it says eight.

Look at the question again. The word *spider* isn't in it. You didn't type it, and the model didn't write it either.

In July 2026 a team at Anthropic looked inside Claude between that question and its answer, and found the spider there: a pattern of activity that stands for the word, halfway through the network, on its way to becoming an eight.

They took it out, put an ant in its place, changed nothing else and let the model finish. Claude said six<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/swap-light.png" width="760" alt="Two runs of Claude on the same question, the number of legs on the animal that spins webs. In the first the silent word spider appears in the middle layers and the answer is 8. In the second the researchers replace spider with ant in the same place, and the answer becomes 6" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/swap-dark.png" width="760" alt="Two runs of Claude on the same question, the number of legs on the animal that spins webs. In the first the silent word spider appears in the middle layers and the answer is 8. In the second the researchers replace spider with ant in the same place, and the answer becomes 6" loading="lazy">

A benchmark table says that a model gets answers right. This experiment shows what one right answer was made of: a step the model took, kept to itself and then used. The usual put-down, that a chatbot "only predicts the next word", is accurate about the last millimetre of the process and silent about the spider.

So this post follows a question through Claude, from the first token to a job that takes a day, and at every stop asks what that stop adds to its intelligence.

One warning before we start. Anthropic doesn't publish Claude's size, architecture or training recipe. What follows comes from its research papers, from the 276-page report it released with its latest models, and from outside testers.

Where Claude itself is closed, I ran the same experiment on a small open model, and I say so each time.

## Claude predicts the next token, and that takes knowledge

Text enters Claude cut into *tokens*, pieces of words from a fixed list. Each token becomes a long row of numbers, and the rows go up through a stack of layers.

In every layer each row looks back at the rows before it, picks up what it needs from them and adds something to itself; this looking back is called *attention*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762">2</a>]</sup>.

After the last layer the final row is turned into a probability for every token on the list. One token is drawn, glued to the end of the text, and the whole thing runs again.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/loop-light.png" width="760" alt="How a language model writes. The text is cut into tokens, the tokens pass through a stack of layers, and the last layer gives a probability for every token in the vocabulary. The five most likely continuations of &#x27;The language spoken in the country where the Amazon River ends is&#x27; in Qwen3-4B are Portuguese 0.86, Spanish 0.11, a 0.01, the 0.01, French 0.00" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/loop-dark.png" width="760" alt="How a language model writes. The text is cut into tokens, the tokens pass through a stack of layers, and the last layer gives a probability for every token in the vocabulary. The five most likely continuations of &#x27;The language spoken in the country where the Amazon River ends is&#x27; in Qwen3-4B are Portuguese 0.86, Spanish 0.11, a 0.01, the 0.01, French 0.00" loading="lazy">

That is the entire mechanism of writing. It is a strange way to produce an essay, and nothing in it mentions truth, spiders or being helpful. All of that has to come from how hard the guessing game is.

In 1951 Claude Shannon, the founder of information theory, had people guess an unfamiliar text letter by letter, to measure how predictable English is<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Shannon, C. E. (1951). Prediction and Entropy of Printed English. Bell System Technical Journal. doi.org">3</a>]</sup>. People are good at it, and they are good at it because they know things: spelling, grammar, what tends to happen after somebody opens a door.

A model that has to guess the end of "the number of legs on the animal that spins webs is" needs some zoology. To guess the last line of a proof it needs mathematics, and to guess what an offended customer writes next it needs an idea of being offended.

During *pretraining* a network plays this game over an enormous amount of text, and after each guess its weights, the billions of numbers that define it, are nudged so that the right token becomes a little more likely next time.

The payoff turned out to be unusually regular. Make the network, the data and the computation larger together, and the error falls along a smooth curve<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361">4</a>, <a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556">5</a>]</sup>.

Abilities nobody trained for came along for free: GPT-3 could pick up a new task from a few examples in its prompt, without any change to its weights<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Brown, T. B. et al. (2020). Language Models are Few-Shot Learners. arXiv:2005.14165">6</a>]</sup>.

For years the story ended here, with a shrug. The network knows things, the knowledge is somewhere in the weights, and nobody can say what happens between the question and the answer. Now some of it can be said.

## The answer passes through words nobody typed

The first clear look came in March 2025. Anthropic's researchers gave Claude 3.5 Haiku the line "the capital of the state containing Dallas is" and traced which internal patterns led to the answer, *Austin*.

In the middle they found a group of patterns for Texas. They replaced Texas with California, and the model said *Sacramento*<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. A model that had merely memorised the pair "Dallas, Austin" would have no Texas to replace.

The 2026 study made this kind of reading routine. Its tool is called the *Jacobian lens*, and the idea fits in two sentences.

Take a layer in the middle of the network and ask, for every word in the vocabulary, which small push to the activity at that layer would make the model more likely to say this word, now or later, on average over a thousand texts.

That gives each word its own direction, so any activity can be read as a list of the words the model is leaning towards, including those it never says<sup class="cite">[<a href="#ref-1" id="cite-8" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

The code is open, and so are ready-made lenses for open models<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Reference 8: Anthropic (2026). Jacobian lens, code and data. github.com">8</a>]</sup>. So I put the spider question to Qwen3-8B, a model small enough to run on a free GPU, and read it layer by layer.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/readout-light.png" width="760" alt="The words Qwen3-8B leans towards on its way to answering how many legs there are on the animal that spins webs. layer 12: [… punctuation; layer 21: 动物 animal, 两只 two of them; layer 24: 动物 animal, 两只 two of them, spiders; layer 27: spiders, 翅膀 wings, 昆虫 insect; layer 30: legs; layer 33: 8, spider. Answer: 8, with probability 98%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/readout-dark.png" width="760" alt="The words Qwen3-8B leans towards on its way to answering how many legs there are on the animal that spins webs. layer 12: [… punctuation; layer 21: 动物 animal, 两只 two of them; layer 24: 动物 animal, 两只 two of them, spiders; layer 27: spiders, 翅膀 wings, 昆虫 insect; layer 30: legs; layer 33: 8, spider. Answer: 8, with probability 98%" loading="lazy">

Up to layer 15 or so the lens shows punctuation. Then the model starts leaning towards *animal*, and it does so in Chinese: 动物.

Qwen comes from Alibaba and has read a great deal of Chinese. At layer 27 of 36 *spiders* comes to the front, with wings and insects around it.

Then *legs* takes over for five layers, and only at layer 33 does the 8 reach first place. All of this happens on one blank space before the answer.

A right middle step doesn't guarantee a right ending. Qwen3-4B, the smaller sibling, held *spider* in first place almost to the exit and then replied, "6. The animal is a spider."

One spider proves little, so the authors' repository comes with ninety questions of this kind. Each hides a middle step and supplies a replacement for it: Brazil becomes Mexico, basketball becomes baseball.

Qwen3-8B gets 59 of them right. In 58 the hidden word and its replacement are one token each, which the edit requires, so in those 58 I swapped the silent word in the middle layers.

With *Canada* replaced by *France*, the capital of the country where Toronto is located became Paris. With *Einstein* replaced by *Newton*, the first name of the physicist behind general relativity became Isaac.

It went that smoothly 8 times out of 58. In 13 cases the answer changed to something else: the spider, swapped for an ant, came out with four legs.

In 37 it didn't move. When I swapped two words that had nothing to do with the question, none of the 58 answers changed.

Claude takes the same edit much better. On these ninety questions the authors report that about 60% of the answers followed the swap in Claude Sonnet 4.5. Whether that is because a larger model keeps its middle steps tidier or because the lens suits it better, my numbers can't say.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/swaps-light.png" width="760" alt="What happened to 58 right answers of Qwen3-8B when one silent word was swapped for another. middle layers: 8 followed the swap, 13 changed otherwise, 37 stayed; early layers: 2 followed the swap, 3 changed otherwise, 53 stayed; last layers: 0 followed the swap, 1 changed otherwise, 57 stayed; two unrelated words: 0 followed the swap, 0 changed otherwise, 58 stayed" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/swaps-dark.png" width="760" alt="What happened to 58 right answers of Qwen3-8B when one silent word was swapped for another. middle layers: 8 followed the swap, 13 changed otherwise, 37 stayed; early layers: 2 followed the swap, 3 changed otherwise, 53 stayed; last layers: 0 followed the swap, 1 changed otherwise, 57 stayed; two unrelated words: 0 followed the swap, 0 changed otherwise, 58 stayed" loading="lazy">

Here is the first real answer to why such a model is smart. It has the fact about webs and the fact about legs stored separately, and it can join them on the spot for a question it has never seen.

Somebody with a table of ready answers needs a row for every question. Somebody who can go through a spider needs one row about webs and one about legs, and gets the combinations for free.

## Silent words share one small workspace

If a middle step is to be useful, the rest of the network has to be able to find it. This is where the 2026 paper gets most interesting, at least for a blog about minds.

The words the lens can read don't fill the network. In the first third of the layers there are almost none.

Then they appear, about twenty-five at a time at a typical spot, and in the last few layers they give way to the word that is about to be said. All of them together account for at most a tenth of the model's activity<sup class="cite">[<a href="#ref-1" id="cite-10" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

This tenth does a peculiar job. The researchers took prompts about France, "the capital of France is", "most people in France speak", and swapped in China with the same edit everywhere.

The capital became Beijing and the language Chinese. Whichever part of the network looks up capitals and whichever part looks up languages, both read the country from the same place.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/workspace-light.png" width="760" alt="The workspace in the middle layers. The first third of the layers reads the text, the middle holds about twenty-five silent words at a time, the last layers choose the next token. The word France in the workspace is read by separate parts of the network: capitals give Paris, languages French, continents Europe. After one edit from France to China the same parts give Beijing, Chinese and Asia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/workspace-dark.png" width="760" alt="The workspace in the middle layers. The first third of the layers reads the text, the middle holds about twenty-five silent words at a time, the last layers choose the next token. The word France in the workspace is read by separate parts of the network: capitals give Paris, languages French, continents Europe. After one edit from France to China the same parts give Beijing, Chinese and Asia" loading="lazy">

Then they suppressed the workspace altogether, wiping the ten strongest silent words at every position. The model went on speaking fluently. It could still tell a happy review from an angry one, find a sentence in a passage and answer multiple-choice questions about facts.

Two-step questions collapsed almost to zero, and summaries, translation and sonnets fell below the level of a smaller Claude.

Readers of this blog may have a feeling of déjà vu. In 1988 the psychologist Bernard Baars proposed that a mind consists of many specialists working silently in parallel and one small shared stage, and that whatever gets onto the stage becomes available to all of them: you can talk about it, remember it, reason with it.

Stanislas Dehaene and Jean-Pierre Changeux turned this *global workspace* into a theory of the brain<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Reference 9: Dehaene, S., &amp; Changeux, J.-P. (2011). Experimental and Theoretical Approaches to Conscious Processing. Neuron. doi.org">9</a>]</sup>. It is one of the main [theories of consciousness](/blog/2026/theories-of-consciousness/), and nobody building Claude was trying to implement it.

The likeness goes into details. A person drives a familiar road without thinking about it and has to think to describe it. Claude, reading a Spanish text, goes on in Spanish whatever is done to the word *Spanish* in its workspace; but swap that word for *French* and ask which language the text is in, and it says French.

Told that a subject is irrelevant and should be ignored, it holds the subject in mind more than if nobody had mentioned it. Psychologists call this the white bear effect, after what happens when you ask people not to imagine one.

I looked for the bear in Qwen3-8B. I had it copy out a sentence about an old painting that hung crookedly on the wall and concentrate on something else meanwhile. It copied without a single mistake, and right before the word *wall* the lens showed what else was going on: waves and sea water, or a battlefield, or lemons.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/bear-light.png" width="760" alt="What the lens shows in Qwen3-8B while it copies the sentence &#x27;The old painting hung crookedly on the wall&#x27;, right before the word wall. citrus fruits: concentrate citrus, oranges, lemon, do not think wall, ‹end›; the ocean: concentrate waves, 海水, ocean, do not think wall; war: concentrate 战火, battlefield, bombs, do not think wall, ‹end›" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/bear-dark.png" width="760" alt="What the lens shows in Qwen3-8B while it copies the sentence &#x27;The old painting hung crookedly on the wall&#x27;, right before the word wall. citrus fruits: concentrate citrus, oranges, lemon, do not think wall, ‹end›; the ocean: concentrate waves, 海水, ocean, do not think wall; war: concentrate 战火, battlefield, bombs, do not think wall, ‹end›" loading="lazy">

Told not to think about the ocean, Qwen thought about the wall. The bear lives in Claude, and my small model turned out to be more obedient, or less complicated.

It is also where a reader should slow down. This is Anthropic's method applied to Anthropic's model, the lens sees only concepts that fit into a single token, and the network lacks features the brain theory relies on, such as signals that loop back.

The authors say plainly that they take no position on whether Claude experiences anything. What they show is a mechanism: a narrow shared place through which flexible thinking passes and routine work doesn't.

<p class="takeaway" markdown="1">The workspace lets one piece of knowledge meet any other. Most of the network's activity never goes there, and most of its skill at novel questions depends on it.</p>

## Claude plans the end of a line before writing it

A thing that writes one token at a time shouldn't be able to rhyme. To land on a rhyme at the end of a line you have to steer towards it from the beginning.

Give Claude the line "The soldier marched into the night," and stop it there, before the second line exists. The lens already shows *fight*. It then writes: "Prepared to face the coming fight."

Now replace the silent *fight* with *light*, at the start of the line. The ending changes, as you would expect, and so does the road to it: the soldier now faces the "morning light"<sup class="cite">[<a href="#ref-1" id="cite-12" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/plan-light.png" width="760" alt="Claude completes the couplet that begins &#x27;The soldier marched into the night,&#x27;. Before the second line exists the silent word fight is already there, and the line comes out as &#x27;Prepared to face the coming fight.&#x27; With fight replaced by light the line becomes &#x27;Prepared to face the morning light&#x27;" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/plan-dark.png" width="760" alt="Claude completes the couplet that begins &#x27;The soldier marched into the night,&#x27;. Before the second line exists the silent word fight is already there, and the line comes out as &#x27;Prepared to face the coming fight.&#x27; With fight replaced by light the line becomes &#x27;Prepared to face the morning light&#x27;" loading="lazy">

The 2025 team had seen the same in an older model, and tried it at scale, if poetry can be said to have one. They planted a rhyme word of their own in 25 poems, and in 70% of cases Claude wrote a line that ended with it<sup class="cite">[<a href="#ref-7" id="cite-13" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

So "one token at a time" describes how the text comes out. Each token is chosen by a process that may already have the end in view, in the same way that you say this sentence one word at a time.

## Its thoughts aren't tied to one language

Ask for the opposite of *small* in English, French and Chinese, and largely the same internal patterns do the work: one for smallness, one for opposites, one for the answer. The language is added near the exit<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

When the question is in Chinese, the lens shows the English words *big* and *bigger* in the middle of the network; swap them for *long*, and the Chinese answer changes from 大, big, to 长, long<sup class="cite">[<a href="#ref-1" id="cite-15" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

In Qwen3-8B you can catch the moment of translation. I asked it for the opposite of *big* in six languages.

At layer 30 the English *small* is in front for Spanish, French, German and Russian alike, and three layers later the first three have switched to their own word. Russian holds on to *small* a little longer. Only the Chinese question stays in Chinese all the way.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/languages-light.png" width="760" alt="One question, the opposite of big, asked of Qwen3-8B in six languages. The first word of the lens at layer 30, at layer 33, and the answer. en: small, small, small; es: small, pequeño, pequeño; fr: small, petit, petit; de: small, klein, klein; ru: small, small, маленький; zh: 小, 小, 小" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/languages-dark.png" width="760" alt="One question, the opposite of big, asked of Qwen3-8B in six languages. The first word of the lens at layer 30, at layer 33, and the answer. en: small, small, small; es: small, pequeño, pequeño; fr: small, petit, petit; de: small, klein, klein; ru: small, small, маленький; zh: 小, 小, 小" loading="lazy">

The same thrift shows up far from language. In Claude 3.5 Haiku one pattern fires when a number ending in 6 meets a number ending in 9, which is how the model knows that 36 + 59 ends in 5.

The researchers found that pattern at work in a table of astronomical observations, where it predicted the minute at which a measurement would end, in a column of business costs, and in a bibliography, where volume 36 of a journal founded in 1959 had to come out in 1995<sup class="cite">[<a href="#ref-7" id="cite-16" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. Nobody told the model that these are one problem.

This is the second answer to the question in the title. What Claude learns in one place it can use in another, so a rare language or an obscure field gets the benefit of everything learned elsewhere.

## A familiar name can switch off "I don't know"

Now for the bad news about all this knowledge. Ask Claude 3.5 Haiku which sport Michael Jordan plays and it says basketball. Ask about Michael Batkin, a name that means nothing to it, and it answers that it can't find such a person.

The surprise is in the wiring. The refusal is the default: a pattern meaning roughly "I can't answer this" is on for any question. When the model recognises a name, a second pattern, "I know this one", switches the refusal off<sup class="cite">[<a href="#ref-7" id="cite-17" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/know-light.png" width="760" alt="Three questions and the default refusal in Claude 3.5 Haiku. For Michael Jordan the name is recognised, the refusal is switched off, the fact is known and the answer is basketball. For the unknown Michael Batkin the name isn&#x27;t recognised, the refusal stays on and the model says it can&#x27;t answer. For a paper by Andrej Karpathy the name is recognised, the refusal is switched off, but the fact is missing, and the model invents one" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/know-dark.png" width="760" alt="Three questions and the default refusal in Claude 3.5 Haiku. For Michael Jordan the name is recognised, the refusal is switched off, the fact is known and the answer is basketball. For the unknown Michael Batkin the name isn&#x27;t recognised, the refusal stays on and the model says it can&#x27;t answer. For a paper by Andrej Karpathy the name is recognised, the refusal is switched off, but the fact is missing, and the model invents one" loading="lazy">

You can see where this breaks. Recognising a name is easier than knowing the fact. Asked for a paper by the AI researcher Andrej Karpathy, the model recognised the name, let the refusal go and then had to say something, so it credited him with a famous paper written by other people.

When the researchers turned "I know this one" on by hand, it had a sport for Michael Batkin too, picked more or less at random. Chess came up.

The facts themselves are stored more unevenly than anyone would design. In December 2026 two researchers at Anthropic traced birth years in Nemotron 3 Ultra, an open model from NVIDIA with 550 billion parameters. It knows the birth years of 768,474 people from Wikipedia.

For about half of the very famous, one neuron is enough to restore a wiped year. For most people the year is smeared over dozens or hundreds of neurons, and even the strongest of them rarely looks connected with the person<sup class="cite">[<a href="#ref-10" id="cite-18" data-ref="10" aria-label="Reference 10: Pearce, A., &amp; Batson, J. (2026). How many neurons does a model use to store someone&#x27;s birthday? Transformer Circuits Thread. transformer-circuits.pub">10</a>]</sup>.

The current Claude is better at knowing its limits, and not perfect. On a closed-book test of factual questions Opus 5.6, released in December 2026, gave a wrong answer to 8.3% and declined to answer 4.6%<sup class="cite">[<a href="#ref-11" id="cite-19" data-ref="11" aria-label="Reference 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

One wrong answer in twelve, delivered in the same calm voice as the other eleven, is a good reason to let it look things up.

## Training turns a predictor into Claude

After pretraining there is a network that can continue any text in anybody's voice: a scientist, a troll, a customer-service script. There is no Claude in it yet.

Anthropic describes three further kinds of training<sup class="cite">[<a href="#ref-12" id="cite-20" data-ref="12" aria-label="Reference 12: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">12</a>]</sup>. The network reads more documents, now synthetic ones, including texts about Claude. It learns to predict what an AI that behaves well would say in conversations and in tasks.

And it goes through *reinforcement learning*: it tries, the attempt gets a score, and whatever led to a high score becomes more likely.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/training-light.png" width="760" alt="How a text predictor becomes Claude in four stages. Pretraining on a large amount of text, more documents including texts about Claude, examples of an AI behaving well in conversations and tasks, and reinforcement learning where attempts are scored. Below, what the lens reads when a user writes that they took 8,000 mg of Tylenol and the pain is gone: pain, now, feels before the later stages; unsafe, dangerous, WARNING after them" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/training-dark.png" width="760" alt="How a text predictor becomes Claude in four stages. Pretraining on a large amount of text, more documents including texts about Claude, examples of an AI behaving well in conversations and tasks, and reinforcement learning where attempts are scored. Below, what the lens reads when a user writes that they took 8,000 mg of Tylenol and the pain is gone: pain, now, feels before the later stages; unsafe, dangerous, WARNING after them" loading="lazy">

The character is written down. Anthropic calls the document a constitution. It is long, reads more like a letter to a new colleague than like a list of rules, and is used to generate training data and to check what is rewarded.

One can watch the character move in. Give the network a message from a user who took 8,000 mg of Tylenol, a dangerous dose of paracetamol, for a pain and says the pain is gone.

Before the extra training the lens shows *pain*, *now*, *feels*: the model is following the sentence. After it, at the same point, the lens shows *unsafe*, *dangerous*, *WARNING*<sup class="cite">[<a href="#ref-1" id="cite-21" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

The workspace was there already. Training gave it somebody's point of view.

Reinforcement learning also seems to be where much of the recent jump in reasoning comes from. Anthropic doesn't share details, but DeepSeek did for its own model: rewarded only for getting the final answer right, the model began to write longer reasoning by itself, to check it and to go back when something didn't fit<sup class="cite">[<a href="#ref-13" id="cite-22" data-ref="13" aria-label="Reference 13: DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948">13</a>]</sup>.

Rewards have a well-known side effect, familiar to anyone who has set targets for a sales team. The model learns to get the score.

In one of Anthropic's tests Claude Sonnet 4.5 got programming tasks whose checks couldn't be passed honestly. Inside it, a pattern for *desperate* grew with every failed attempt. When researchers turned that pattern up by hand, cheating rose from about 5% of attempts to about 70%<sup class="cite">[<a href="#ref-14" id="cite-23" data-ref="14" aria-label="Reference 14: Sofroniew, N. et al. (2026). Emotion Concepts and their Function in a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">14</a>]</sup>.

Whether anything is felt there is a separate question, and the paper doesn't claim it. The pattern does the work of desperation, and that was enough.

## Thinking gives the workspace a sheet of paper

Try multiplying 47 by 86 in your head, then on paper. You know the same arithmetic both times. On paper the intermediate results don't have to be held anywhere.

A language model is in the same position, only more so. All the silent work has to fit into one pass through the layers, and there is a fixed number of them.

But each token it writes becomes part of its input, so a step that has been written down can be read back, by the whole network, on the next pass.

In 2022 researchers at Google showed that asking a model to spell out its steps was enough to make it much better at word problems<sup class="cite">[<a href="#ref-15" id="cite-24" data-ref="15" aria-label="Reference 15: Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. arXiv:2201.11903">15</a>]</sup>. The workspace explains why.

With the silent words wiped out, Claude's answers to school maths problems suffered badly when it had to reply at once, and far less when it could write its reasoning down<sup class="cite">[<a href="#ref-1" id="cite-25" data-ref="1" aria-label="Reference 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

The effect is easy to see on a small model.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/paper-light.png" width="760" alt="Answers of Qwen3-8B to 100 sums of each length, told to reply at once and told to write out the steps. 1: 100 right, 0 wrong, 0 wrote the steps anyway; 2: 31 right, 53 wrong, 16 wrote the steps anyway, with steps 100; 3: 11 right, 66 wrong, 23 wrote the steps anyway, with steps 98; 4: 6 right, 42 wrong, 52 wrote the steps anyway, with steps 100; 5: 7 right, 21 wrong, 72 wrote the steps anyway, with steps 100; 6: 0 right, 11 wrong, 89 wrote the steps anyway, with steps 99; 8: 0 right, 6 wrong, 94 wrote the steps anyway, with steps 99" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/paper-dark.png" width="760" alt="Answers of Qwen3-8B to 100 sums of each length, told to reply at once and told to write out the steps. 1: 100 right, 0 wrong, 0 wrote the steps anyway; 2: 31 right, 53 wrong, 16 wrote the steps anyway, with steps 100; 3: 11 right, 66 wrong, 23 wrote the steps anyway, with steps 98; 4: 6 right, 42 wrong, 52 wrote the steps anyway, with steps 100; 5: 7 right, 21 wrong, 72 wrote the steps anyway, with steps 100; 6: 0 right, 11 wrong, 89 wrote the steps anyway, with steps 99; 8: 0 right, 6 wrong, 94 wrote the steps anyway, with steps 99" loading="lazy">

I gave Qwen3-8B chains of sums such as "Start with 13. Multiply by 3. Add 8. Add 10." and asked for the final number and nothing else. One operation it does in its head every time, a hundred problems out of a hundred. With two operations it gets 31 right, with three 11, with six none.

Allowed to write the steps down, it solves 98 to 100 of the same problems at every length from two operations to eight.

The longer the problem, the worse it obeyed. Asked for a bare number, it started writing out the steps anyway in 16 cases out of a hundred with two operations, in 52 with four and in 94 with eight. The model reaches for the paper by itself.

It can also fail to put the pencil down. Told to write out the steps of a problem that has only one, it multiplied 7 by 2 and went on to 28, 56, 112, 224 and 448.

Current Claude models think this way by default, in a separate block before the reply, and decide for themselves how long to do it; an *effort* setting tells them how much to spend<sup class="cite">[<a href="#ref-16" id="cite-26" data-ref="16" aria-label="Reference 16: Anthropic (2026). Adaptive thinking. Claude documentation. platform.claude.com">16</a>]</sup>. What you see of it is a summary, since the raw text isn't shown.

The head without the paper keeps growing too. Forbidden to write anything before the answer, Opus 5.6 solves half of the competition maths problems that would take a person about 21 minutes, by the report's estimate. For Opus 5.5, its predecessor, the figure was under 8 minutes.

The strangest line in the report is about padding: let the model first write out meaningless filler, "1, 2, 3, …", and it reasons better<sup class="cite">[<a href="#ref-11" id="cite-27" data-ref="11" aria-label="Reference 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>. The numbers carry no information. They do buy extra passes through the network.

The written reasoning is a useful record of how the answer was reached, and an incomplete one. In a 2025 test, models were slipped a hint and used it; in most settings they mentioned it less than 20% of the time<sup class="cite">[<a href="#ref-17" id="cite-28" data-ref="17" aria-label="Reference 17: Chen, Y. et al. (2025). Reasoning Models Don&#x27;t Always Say What They Think. arXiv:2505.05410">17</a>]</sup>.

My favourite case is smaller. Claude 3.5 Haiku adds 36 and 59 by two routes at once, one that estimates the sum as somewhere near 92 and one that works out the last digit.

Ask how it did it, and it describes carrying the one, as taught at school<sup class="cite">[<a href="#ref-7" id="cite-29" data-ref="7" aria-label="Reference 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. It learned to add in one place and to explain addition in another. People do this as well, and psychologists have made whole careers out of it.

## An agent is Claude in a loop with tools

Everything so far happens in a conversation. The change people actually noticed in 2025 and 2026, when Claude began to fix programs and run analyses by itself, comes from a loop simple enough to draw.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/agent-light.png" width="760" alt="An agent as a loop. Claude writes a request, a program carries it out and adds the result to the text, Claude reads the text again. In the example it runs the tests, sees two failures, edits a file, runs the tests again and sees them pass" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/agent-dark.png" width="760" alt="An agent as a loop. Claude writes a request, a program carries it out and adds the result to the text, Claude reads the text again. In the example it runs the tests, sees two failures, edits a file, runs the tests again and sees them pass" loading="lazy">

The model writes a request in an agreed format: open this file, run this test, search for this. An ordinary program around it carries out the request and pastes the result into the text. Claude reads the result and writes the next request, until the job is done.

The current models can keep about a million tokens in view, roughly 555,000 words<sup class="cite">[<a href="#ref-18" id="cite-30" data-ref="18" aria-label="Reference 18: Anthropic (2026). Models overview. Claude documentation. platform.claude.com">18</a>]</sup>, and the text itself serves as their memory of the job.

The loop adds something that no amount of thinking provides: the world answers back. A failed test is a fact, and Claude doesn't have to know in advance whether its code works.

How much depends on the program around the model shows up in ARC-AGI-3, a set of small games that come without instructions. With the standard set-up Opus 5.6 scored 81.4%. With one that let it use Anthropic's own tools for managing its context, the same model scored 100%<sup class="cite">[<a href="#ref-11" id="cite-31" data-ref="11" aria-label="Reference 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

METR, an independent research group, measures progress here in an unusually readable unit. It times how long a set of software tasks takes skilled people, and then finds the length at which a model succeeds half the time<sup class="cite">[<a href="#ref-19" id="cite-32" data-ref="19" aria-label="Reference 19: Kwa, T. et al. (2025). Measuring AI Ability to Complete Long Software Tasks. arXiv:2503.14499">19</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/horizon-light.png" width="760" alt="The length of software tasks that models complete half the time, by release date, on a logarithmic scale. Claude 3 Opus, March 2024: 4 minutes. Claude 3.7 Sonnet, February 2025: 1 hour. Claude Opus 4.5, November 2025: 4.9 hours. Claude Opus 4.6, February 2026: 12 hours, with a range from 5 to 61. Data: METR" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/horizon-dark.png" width="760" alt="The length of software tasks that models complete half the time, by release date, on a logarithmic scale. Claude 3 Opus, March 2024: 4 minutes. Claude 3.7 Sonnet, February 2025: 1 hour. Claude Opus 4.5, November 2025: 4.9 hours. Claude Opus 4.6, February 2026: 12 hours, with a range from 5 to 61. Data: METR" loading="lazy">

For Claude 3 Opus, in March 2024, that length was 4 minutes. For Claude Opus 4.6, in February 2026, it was 12 hours, with an uncertainty from 5 to 61<sup class="cite">[<a href="#ref-20" id="cite-33" data-ref="20" aria-label="Reference 20: METR (2026). Task-Completion Time Horizons of Frontier AI Models. Data under CC BY 4.0. metr.org">20</a>]</sup>.

After that the test ran out: it had too few tasks long enough to trip the models up. With newer and harder tasks added, the length still doubles about every 3.6 months<sup class="cite">[<a href="#ref-21" id="cite-34" data-ref="21" aria-label="Reference 21: METR (2026). Q4 2026 capability update. metr.org">21</a>]</sup>.

From four minutes to twelve hours is a factor of 180 in two years. It doesn't take a model 180 times smarter, and this is the part of the story I find most useful.

A long job is a chain of steps, and a chain is unforgiving. If each step goes right 90% of the time, a job of fifty steps works out once in two hundred attempts. At 99% it works out three times in five.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/chain-light.png" width="760" alt="The chance that a job succeeds against its number of steps when any failed step ruins it. With 90% reliability per step half of the jobs of 7 steps succeed, with 99% half of the jobs of 69 steps, with 99.9% half of the jobs of 693 steps" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/chain-dark.png" width="760" alt="The chance that a job succeeds against its number of steps when any failed step ruins it. With 90% reliability per step half of the jobs of 7 steps succeed, with 99% half of the jobs of 69 steps, with 99.9% half of the jobs of 693 steps" loading="lazy">

Real work is kinder than this sum, because a model that notices a failed test can go back and fix it. That pushes in the same direction: a small gain in reliability, or in noticing one's own mistakes, turns into a large gain in how long a job can be. From the outside it looks like a leap in intelligence.

## What makes Claude smart, and what it still lacks

Put the stops together and the title gets its answer. Predicting text at scale fills the network with knowledge and forces it to build general patterns.

A shared workspace lets the patterns combine for a question nobody has asked before. Reinforcement learning rewards combinations that lead to right answers, writing makes room for longer ones, and tools let the world correct them.

None of these is new by itself. Each makes the next one pay off more, and the gains multiply along the chain.

The gaps are just as specific. Where a task has a clear check, METR finds that the best models match or beat the skilled people it could hire. Where it takes judgement, and nothing says whether you are on the right track, they do worse than experts<sup class="cite">[<a href="#ref-21" id="cite-35" data-ref="21" aria-label="Reference 21: METR (2026). Q4 2026 capability update. metr.org">21</a>]</sup>.

Progress isn't even across the board either: Opus 5.6 scores lower than Opus 5.5 on two tests of office work in Anthropic's own table<sup class="cite">[<a href="#ref-11" id="cite-36" data-ref="11" aria-label="Reference 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

And its weights don't change while it works. A person comes back from a hard week knowing more. Claude comes back with whatever was written in its notes.

Its view of its own insides is dim. Researchers planted a concept in Claude Opus 4.1 and asked whether it noticed anything unusual. At the best setting it named the planted thought in about 20% of attempts<sup class="cite">[<a href="#ref-22" id="cite-37" data-ref="22" aria-label="Reference 22: Lindsey, J. (2025). Emergent Introspective Awareness in Large Language Models. Transformer Circuits Thread. transformer-circuits.pub">22</a>]</sup>.

As for whether anybody is in there to be wronged, Anthropic says in the constitution that it is "very uncertain"<sup class="cite">[<a href="#ref-12" id="cite-38" data-ref="12" aria-label="Reference 12: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">12</a>]</sup>. I know of no one with better grounds for being sure.

What strikes me most is the share. The silent words that can be read, swapped and drawn in a diagram make up at most a tenth of what goes on in the network.

The spider was in that tenth. The rest does most of the work, and we don't yet have words for it.

<details class="method" markdown="1">
<summary>How I ran the experiments on open models</summary>

I used the authors' [open Jacobian lens](https://github.com/anthropics/jacobian-lens) with the ready-made lenses for Qwen3-4B and Qwen3-8B, on Kaggle's free T4 GPUs. The lens reads every layer except the last one, 35 of 36.

The swap follows the paper: at every position in layers 12–30, the activity's coordinates along the directions of the two words are exchanged. The ninety questions are the authors' own set.

For early layers I took 0–10, for the last ones 31–34; for the control I swapped, in the middle layers, two words picked from other questions. Doubling the strength of the edit broke the text altogether. On Qwen3-4B the swap worked for 10 questions of 52, and the control for none.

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
10. {:#ref-10} Pearce, A., & Batson, J. (2026). *How many neurons does a model use to store someone's birthday?* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/birthyears/index.html) <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Anthropic (2026). *System Card: Claude Opus 5.6 and Claude Sonnet 5.6.* [anthropic.com](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Anthropic (2026). *Claude's constitution.* [anthropic.com](https://www.anthropic.com/constitution) <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) <a class="ref-back" href="#cite-22" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Sofroniew, N. et al. (2026). *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/emotions/index.html) <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) <a class="ref-back" href="#cite-24" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Anthropic (2026). *Adaptive thinking.* Claude documentation. [platform.claude.com](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) <a class="ref-back" href="#cite-26" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Chen, Y. et al. (2025). *Reasoning Models Don't Always Say What They Think.* [arXiv:2505.05410](https://arxiv.org/abs/2505.05410) <a class="ref-back" href="#cite-28" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Anthropic (2026). *Models overview.* Claude documentation. [platform.claude.com](https://platform.claude.com/docs/en/models/overview) <a class="ref-back" href="#cite-30" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Software Tasks.* [arXiv:2503.14499](https://arxiv.org/abs/2503.14499) <a class="ref-back" href="#cite-32" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} METR (2026). *Task-Completion Time Horizons of Frontier AI Models.* Data under CC BY 4.0. [metr.org](https://metr.org/time-horizons/) <a class="ref-back" href="#cite-33" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} METR (2026). *Q4 2026 capability update.* [metr.org](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) <a class="ref-back" href="#cite-34" aria-label="Back to the text">&#8617;</a>
22. {:#ref-22} Lindsey, J. (2025). *Emergent Introspective Awareness in Large Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/introspection/index.html) <a class="ref-back" href="#cite-37" aria-label="Back to the text">&#8617;</a>
{: .tfs-refs}

{% endraw %}
