# Ví dụ prompt QA đầy đủ (WebQTest-1015)

Câu hỏi: *what town did justin bieber grew up in* · gold: Stratford, Canada · topic entity: Justin Bieber

Reader: Llama-3.1-8B-Instruct, greedy (temperature 0). T0 / P2 / P2h: context = top-100 triple của RBF (`webqsp_rbfnb_bge_wl_sparql2_s42`), dựng lại bằng `reason/prompt_lab.py` / `reason/qa_lab.py`; response lấy từ cache `results/qa_lab/t4/calls_t4*.jsonl` (khớp đúng hash của prompt + tham số sinh).

## T0 — prompt triple gốc của SubgraphRAG

**[0] system**

````
Based on the triplets retrieved from a knowledge graph, please answer the question. Please return formatted answers as a list, each prefixed with "ans:".
````

**[1] user**

````
Triplets:
(Lou Seal,sports.mascot.team,San Francisco Giants)
(San Francisco Giants,sports.sports_team.championships,2012 World Series)
(San Francisco Giants,sports.sports_championship_event.champion,2014 World Series)
(San Francisco Giants,time.participant.event,2014 Major League Baseball season)
...
(San Francisco Giants,baseball.baseball_team.league,National League)
(m.0crtd80,sports.sports_league_participation.league,National League West)
(San Francisco Giants,sports.sports_team.location,San Francisco)
(San Francisco Giants,sports.sports_team.sport,Baseball)
(m.05n6dtn,baseball.baseball_team_stats.team,San Francisco Giants)


Question:
What year did the team with mascot named Lou Seal win the World Series?
````

**[2] assistant**

````
To find the year the team with mascot named Lou Seal won the World Series, we need to find the team with mascot named Lou Seal and then find the year they won the World Series.

From the triplets, we can see that Lou Seal is the mascot of the San Francisco Giants.

Now, we need to find the year the San Francisco Giants won the World Series.

From the triplets, we can see that San Francisco Giants won the 2010 World Series and 2012 World Series and 2014 World Series.

So, the team with mascot named Lou Seal (San Francisco Giants) won the World Series in 2010, 2012, and 2014.

Therefore, the formatted answers are:

ans: 2014 (2014 World Series)
ans: 2012 (2012 World Series)
ans: 2010 (2010 World Series)
````

**[3] user**

````
Triplets:
(Justin Bieber,people.person.place_of_birth,London)
(Justin Bieber,music.artist.origin,Stratford)
(Justin Bieber,common.topic.notable_types,Musical Artist)
(London,common.topic.notable_types,City/Town/Village)
(Stratford,common.topic.notable_types,City/Town/Village)
(m.0gxnny8,people.place_lived.location,Canada)
(Justin Bieber,people.person.places_lived,m.0gxnny8)
(Justin Bieber,people.person.places_lived,m.0kt8f87)
(m.0kt8f87,people.place_lived.location,Stratford)
(Canada,common.topic.notable_types,Country)
(Justin Bieber,music.featured_artist.recordings,Live My Life)
...
(Pattie Mallette,common.topic.notable_types,Author)
(Never Let You Go,common.topic.notable_types,Composition)
(Never Let You Go,common.topic.notable_types,Canonical Version)
(All Around The World,common.topic.notable_types,Composition)
(Bigger,common.topic.notable_types,Canonical Version)
(Never Let You Go,common.topic.notable_types,Musical Album)
(Bigger,common.topic.notable_types,Composition)
(First Dance,common.topic.notable_types,Composition)


Question:
what town did justin bieber grew up in?
````

**Response**

````
To find the town where Justin Bieber grew up, we need to find the location where he lived.

From the triplets, we can see that Justin Bieber lived in Stratford.

Therefore, the formatted answer is:

ans: Stratford
````

## P2 — reasoning path + danh sách ứng viên + chỉ dẫn

**[0] system**

````
Based on the triplets retrieved from a knowledge graph, please answer the question. Please return formatted answers as a list, each prefixed with "ans:". The evidence is given as reasoning paths that start at the entity of the question. First decide which chain of relations the question asks for, then answer with the entities at the end of the paths that follow that chain and satisfy every condition of the question (time, type, role, location). Several answers are allowed.
````

**[1] user**

````
Reasoning paths (from the question entity, most relevant first):
1. Lou Seal -> team -> San Francisco Giants
2. Lou Seal -> team -> San Francisco Giants -> championships -> 2012 World Series
3. Lou Seal -> team -> San Francisco Giants -> champion -> 2014 World Series
4. Lou Seal -> team -> San Francisco Giants -> event -> 2014 Major League Baseball season
5. Lou Seal -> team -> San Francisco Giants -> event -> 2010 World Series
6. Lou Seal -> team -> San Francisco Giants -> event -> 2010 Major League Baseball season
7. Lou Seal -> team -> San Francisco Giants -> championships -> 2014 World Series
8. Lou Seal -> team -> San Francisco Giants -> team mascot -> Crazy Crab
...
28. Lou Seal -> team -> San Francisco Giants -> event -> 2012 Major League Baseball season
29. Lou Seal -> team -> San Francisco Giants -> league -> National League
30. Lou Seal -> team -> San Francisco Giants -> league -> National League -> league (of) -> New York Giants
31. Lou Seal -> team -> San Francisco Giants -> location -> San Francisco
32. Lou Seal -> team -> San Francisco Giants -> sport -> Baseball

Candidate answers (path ends): San Francisco Giants; 2012 World Series; 2014 World Series; 2014 Major League Baseball season; 2010 World Series; 2010 Major League Baseball season; Crazy Crab; Bill Neukom; San Francisco; AT&T Park; New York Giants; National League; Black; New York Gothams; 2012 Major League Baseball season; Baseball


Question:
What year did the team with mascot named Lou Seal win the World Series?
````

**[2] assistant**

````
To find the year the team with mascot named Lou Seal won the World Series, we need to find the team with mascot named Lou Seal and then find the year they won the World Series.

From the paths, we can see that Lou Seal is the mascot of the San Francisco Giants.

Now, we need to find the year the San Francisco Giants won the World Series.

From the paths, we can see that San Francisco Giants won the 2010 World Series and 2012 World Series and 2014 World Series.

So, the team with mascot named Lou Seal (San Francisco Giants) won the World Series in 2010, 2012, and 2014.

Therefore, the formatted answers are:

ans: 2014 (2014 World Series)
ans: 2012 (2012 World Series)
ans: 2010 (2010 World Series)
````

**[3] user**

````
Reasoning paths (from the question entity, most relevant first):
1. Justin Bieber -> place of birth -> London
2. Justin Bieber -> origin -> Stratford
3. Justin Bieber -> notable types -> Musical Artist
4. Justin Bieber -> place of birth -> London -> notable types -> City/Town/Village
...
36. Justin Bieber -> places lived -> location -> Canada -> containedby (of) -> Stratford
37. Justin Bieber -> origin -> Stratford -> containedby -> Canada -> containedby (of) -> London
38. Justin Bieber -> origin -> Stratford -> containedby -> Canada -> notable types -> Country
39. Justin Bieber -> place of birth -> London -> containedby -> Canada -> containedby (of) -> Stratford
40. Justin Bieber -> origin -> Stratford -> containedby -> Ontario

Candidate answers (path ends): London; Stratford; Musical Artist; City/Town/Village; Canada; Country; Beautiful; Live My Life (Jaywalker remix); Where Are U Now; Runaway Love (remix); #thatPower; Where Are Ü Now; Live My Life (Party Rock remix); Foreign Remix; Live My Life; Wont Stop (feat. Justin Bieber); Next to You; Lolly; Little Bird; #Thatpower; Wait For a Minute; Gas Pedal; #thatPOWER; Ontario; Area codes 519 and 226


Question:
what town did justin bieber grew up in?
````

**Response**

````
To find the town where Justin Bieber grew up, we need to find the origin of Justin Bieber.

From the paths, we can see that Justin Bieber's origin is Stratford.

Therefore, the formatted answer is:

ans: Stratford
````

## P2h — P2 + "Other facts" (mọi triple top-100 không nằm trên path hiển thị)

**[0] system**

````
Based on the triplets retrieved from a knowledge graph, please answer the question. Please return formatted answers as a list, each prefixed with "ans:". The evidence is given as reasoning paths that start at the entity of the question. First decide which chain of relations the question asks for, then answer with the entities at the end of the paths that follow that chain and satisfy every condition of the question (time, type, role, location). Several answers are allowed.
````

**[1] user**

````
Reasoning paths (from the question entity, most relevant first):
1. Lou Seal -> team -> San Francisco Giants
2. Lou Seal -> team -> San Francisco Giants -> championships -> 2012 World Series
3. Lou Seal -> team -> San Francisco Giants -> champion -> 2014 World Series
4. Lou Seal -> team -> San Francisco Giants -> event -> 2014 Major League Baseball season
5. Lou Seal -> team -> San Francisco Giants -> event -> 2010 World Series
...
27. Lou Seal -> team -> San Francisco Giants -> event -> 2010 World Series -> locations -> AT&T Park
28. Lou Seal -> team -> San Francisco Giants -> event -> 2012 Major League Baseball season
29. Lou Seal -> team -> San Francisco Giants -> league -> National League
30. Lou Seal -> team -> San Francisco Giants -> league -> National League -> league (of) -> New York Giants
31. Lou Seal -> team -> San Francisco Giants -> location -> San Francisco
32. Lou Seal -> team -> San Francisco Giants -> sport -> Baseball

Candidate answers (path ends): San Francisco Giants; 2012 World Series; 2014 World Series; 2014 Major League Baseball season; 2010 World Series; 2010 Major League Baseball season; Crazy Crab; Bill Neukom; San Francisco; AT&T Park; New York Giants; National League; Black; New York Gothams; 2012 Major League Baseball season; Baseball


Question:
What year did the team with mascot named Lou Seal win the World Series?
````

**[2] assistant**

````
To find the year the team with mascot named Lou Seal won the World Series, we need to find the team with mascot named Lou Seal and then find the year they won the World Series.

From the paths, we can see that Lou Seal is the mascot of the San Francisco Giants.

Now, we need to find the year the San Francisco Giants won the World Series.

From the paths, we can see that San Francisco Giants won the 2010 World Series and 2012 World Series and 2014 World Series.

So, the team with mascot named Lou Seal (San Francisco Giants) won the World Series in 2010, 2012, and 2014.

Therefore, the formatted answers are:

ans: 2014 (2014 World Series)
ans: 2012 (2012 World Series)
ans: 2010 (2010 World Series)
````

**[3] user**

````
Reasoning paths (from the question entity, most relevant first):
1. Justin Bieber -> place of birth -> London
2. Justin Bieber -> origin -> Stratford
3. Justin Bieber -> notable types -> Musical Artist
4. Justin Bieber -> place of birth -> London -> notable types -> City/Town/Village
5. Justin Bieber -> origin -> Stratford -> notable types -> City/Town/Village
6. Justin Bieber -> origin -> Stratford -> notable types -> City/Town/Village -> notable types (of) -> London
7. Justin Bieber -> place of birth -> London -> notable types -> City/Town/Village -> notable types (of) -> Stratford
8. Justin Bieber -> places lived -> location -> Canada
....
35. Justin Bieber -> places lived -> location -> Stratford -> containedby -> Canada
36. Justin Bieber -> places lived -> location -> Canada -> containedby (of) -> Stratford
37. Justin Bieber -> origin -> Stratford -> containedby -> Canada -> containedby (of) -> London
38. Justin Bieber -> origin -> Stratford -> containedby -> Canada -> notable types -> Country
39. Justin Bieber -> place of birth -> London -> containedby -> Canada -> containedby (of) -> Stratford
40. Justin Bieber -> origin -> Stratford -> containedby -> Ontario

Candidate answers (path ends): London; Stratford; Musical Artist; City/Town/Village; Canada; Country; Beautiful; Live My Life (Jaywalker remix); Where Are U Now; Runaway Love (remix); #thatPower; Where Are Ü Now; Live My Life (Party Rock remix); Foreign Remix; Live My Life; Wont Stop (feat. Justin Bieber); Next to You; Lolly; Little Bird; #Thatpower; Wait For a Minute; Gas Pedal; #thatPOWER; Ontario; Area codes 519 and 226

Other facts:
(Live My Life,common.topic.notable_types,Composition)
(Beautiful,common.topic.notable_types,Composition)
(Beautiful,common.topic.notable_types,Musical Recording)
(Lolly,common.topic.notable_types,Musical Recording)
(#thatPOWER,common.topic.notable_types,Musical Recording)
(#Thatpower,common.topic.notable_types,Musical Recording)
(#thatPOWER,common.topic.notable_types,Canonical Version)
(Lolly,common.topic.notable_types,Musical Recording)
(Foreign Remix,common.topic.notable_types,Musical Recording)
(Live My Life,common.topic.notable_types,Musical Recording)
(Next to You,common.topic.notable_types,Musical Recording)
....


Question:
what town did justin bieber grew up in?
````

**Response**

````
To find the town where Justin Bieber grew up, we need to find the origin of Justin Bieber.

From the paths, we can see that Justin Bieber's origin is Stratford.

Therefore, the formatted answer is:

ans: Stratford
````

## REL-RAG — prompt của tác giả (output K_80_M_120, `sample_804.txt`)

Prompt = nội dung `sample_804.txt` + `post_str` của script tác giả (`RAPL/generate_answers_llama31_8b.py`), một lượt user, chat template Llama-3.1 với system block mặc định; sinh: temperature 0, top_p 1, repetition_penalty 1.25, seed 1, max_tokens 3000 (finish: stop, 323 token sinh, 290 token prompt).

**[0] system**

````
Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024
````

**[1] user**

````
Answer the following question: 

 what town did justin bieber grew up in. 

 we have collected some reasoning paths from a knowledge graph to help answer it. You can use these additional knowledge when formulating the answer if you think they are helpful.

Justin Bieber -> people.person.place_of_birth -> London
Justin Bieber -> people.person.places_lived -> m.0gxnny8
Justin Bieber -> people.person.places_lived -> m.0kt8f87
Justin Bieber -> music.artist.origin -> Stratford -> base.wikipedia_infobox.settlement.area_code -> Area codes 519 and 226
Justin Bieber -> people.person.places_lived -> m.0gxnny8 -> people.place_lived.location -> Canada
Justin Bieber -> people.person.place_of_birth -> London -> base.wikipedia_infobox.settlement.area_code -> Area codes 519 and 226

    Answer the question, also tell me if you used the provided knowledge above.
    Now think step by step and answer this question. Use the following template for your final answers:
    <Some thinking process here>
    <Solution>
    1. The answer is: <Your answer here>
    2. I used the provided knowledge: <Yes/No>, followed by your explanation
````

**Response (đầy đủ)**

````
To find out where Justin Bieber grew up, let's analyze the given information:

The first piece of information tells us that Justin Bieber was born in "London". However, there might be multiple places called 'London', so further clarification would be needed.

We then see two more pieces of information stating he lived at locations with IDs `m.0gxnny8` and `m.0kt8f87`. Unfortunately, without knowing which specific location corresponds to each ID or their exact names, we cannot determine his place of residence based on this alone.

However, another clue mentions that Justin Bieber originated from an area known as "Stratford" under the category of origin (music artist). This seems like our most promising lead yet because now we know one possible city associated directly with him - not necessarily birthplace but rather hometown.

Furthermore, looking into Stratford, Ontario, specifically its geographical region reveals that it falls within the Canadian province of Ontario, using area code numbers 519 and 226. We already had seen earlier that both London and Stratford share similar area codes; however, since Stratford has been explicitly mentioned alongside being part of his musical origins, along side having geographic overlap between them via shared postal areas, makes it likely candidate for answering the query about growing-up-town.


<Solution>

1. The answer is: Stratford 
2. I used the provided knowledge: Yes,
   Specifically, I relied heavily upon the fact that Justin Bieber originates from Stratford according to his background as a musician ("origin"), combined with other supporting evidence such as overlapping regional identifiers among cities involved.
````
