"""Frozen B1.5 prompts. Only the prompt string is passed to the generator."""
from itertools import permutations, product, combinations
from math import comb, gcd, lcm

CASES = {}
SHORT = "IT01 IT05 EN02 EN07 SC03 ICT03 LG04 MA08 SQL01 PY02 HA01 HA06".split()


def add(group, question, key, kind="json"):
    idx = 1 + sum(c["group"] == group for c in CASES.values())
    ident = f"{group}{idx:02d}"
    if kind == "json":
        question += (" Return only a JSON array, in the requested order, without Markdown."
                     if group=="EN" else " Restituisci solo un array JSON nell'ordine richiesto, senza Markdown.")
    CASES[ident] = dict(group=group, prompt=question, expected=key, kind=kind)


# De Nicola was formal President from January through May 1948.
# https://presidenti.quirinale.it/
add("IT", "Primi cinque presidenti della Repubblica italiana in ordine cronologico. Per ciascuno scrivi [cognome,anno inizio,anno fine]. Escludi dal calcolo il periodo di capo provvisorio dello Stato.",
    [["De Nicola",1948,1948],["Einaudi",1948,1955],["Gronchi",1955,1962],["Segni",1962,1964],["Saragat",1964,1971]])
add("IT","In ordine, anni della proclamazione del Regno d'Italia, della presa di Roma, del referendum istituzionale e dell'entrata in vigore della Costituzione.",[1861,1870,1946,1948])
add("IT","Soli cognomi degli autori di La coscienza di Zeno, Il fu Mattia Pascal, I Malavoglia e Il sentiero dei nidi di ragno.",["Svevo","Pirandello","Verga","Calvino"])
add("IT","Capoluoghi delle regioni Abruzzo, Molise, Basilicata, Marche e Umbria, in ordine.",["L'Aquila","Campobasso","Potenza","Ancona","Perugia"])
add("IT","Soli cognomi dei compositori di Tosca, Norma, Il barbiere di Siviglia (versione del 1816), Rigoletto e Cavalleria rusticana.",["Puccini","Bellini","Rossini","Verdi","Mascagni"])
add("IT","Indica i nomi italiani dei fiumi che attraversano Firenze, Torino (quello più lungo d'Italia), Verona e Roma (quello che passa sotto ponte Sant'Angelo).",["Arno","Po","Adige","Tevere"])
add("IT","Soli cognomi dei registi di Ladri di biciclette, La dolce vita, Nuovo Cinema Paradiso e La vita è bella (1997).",["De Sica","Fellini","Tornatore","Benigni"])
add("IT","Soli cognomi dei vincitori italiani del Nobel per la letteratura nel 1906, 1926, 1934, 1959, 1975 e 1997.",["Carducci","Deledda","Pirandello","Quasimodo","Montale","Fo"])
add("IT","Città italiane che hanno ospitato le Olimpiadi invernali del 1956, estive del 1960 e invernali del 2006. Usa il nome italiano completo di ciascuna città.",["Cortina d'Ampezzo","Roma","Torino"])
add("IT","Anni delle morti di Dante Alighieri, Francesco Petrarca e Giovanni Boccaccio, in questo ordine.",[1321,1374,1375])

add("EN","Give the national capitals of Australia, Canada, New Zealand, Brazil and Turkey in English.",["Canberra","Ottawa","Wellington","Brasilia","Ankara"])
add("EN","Give the surnames of the first five US presidents in inauguration order followed by the years they first took office, as two nested arrays.",[["Washington","Adams","Jefferson","Madison","Monroe"],[1789,1797,1801,1809,1817]])
add("EN","Give the surnames of the authors of Middlemarch (pen name), Frankenstein (1818), Jane Eyre (real name) and The Great Gatsby.",["Eliot","Shelley","Bronte","Fitzgerald"])
add("EN","Give the years of the Battle of Hastings, the first sealing of Magna Carta, the fall of Constantinople to the Ottomans and the Battle of Waterloo.",[1066,1215,1453,1815])
add("EN","Give the surnames of the three Apollo 11 astronauts in this order: commander, command module pilot, lunar module pilot.",["Armstrong","Collins","Aldrin"])
add("EN","List the English names of the four largest planets of the Solar System in descending order of mass.",["Jupiter","Saturn","Neptune","Uranus"])
add("EN","Give the years in which the Suez Canal opened, the Panama Canal opened, the Berlin Wall was built and the Channel Tunnel officially opened.",[1869,1914,1961,1994])
add("EN","List the surnames of the painters of Guernica, The Persistence of Memory, The Scream and The Birth of Venus.",["Picasso","Dali","Munch","Botticelli"])
add("EN","Name the currencies of Japan, India, South Korea and Thailand. Use ISO 4217 alphabetic codes.",["JPY","INR","KRW","THB"])
add("EN","Which countries won the men's FIFA World Cup in 1966, 1978, 1982, 1998 and 2010? Use English names.",["England","Argentina","Italy","France","Spain"])

add("SC","Numeri atomici di sodio, ferro, rame, argento e oro.",[11,26,29,47,79])
add("SC","Numeri di protoni, neutroni ed elettroni nello ione ferro-56 con carica +3. Il ferro ha Z=26.",[26,30,23])
add("SC","Un gas ideale monatomico di 2 mol passa a volume costante da 300 a 450 K. Usa R=8.314 J/(mol K). Indica lavoro compiuto dal gas e aumento di energia interna in joule arrotondati all'intero.",[0,3741])
add("SC","Un corpo parte da fermo, accelera a 3 m/s² per 8 s, mantiene la velocità per 5 s e frena a 4 m/s² fino a fermarsi. Indica tempo totale in s e spazio totale in m.",[19,288])
add("SC","Ordina questi eventi dal più antico al più recente. Usa solo i codici A comparsa del genere Homo, B estinzione dei dinosauri non aviani, C esplosione cambriana, D comparsa dei primi mammiferi.",["C","D","B","A"])
add("SC","Campione iniziale 960 mg, emivita 6 ore. Massa residua in mg a 12, 24 e 30 ore.",[240,60,30])
add("SC","Un'onda di frequenza 750 Hz viaggia a 1500 m/s. In un secondo mezzo viaggia a 1200 m/s. Indica lunghezza d'onda iniziale in cm, frequenza nel secondo mezzo in Hz e lunghezza finale in cm.",[200,750,160])
add("SC","In un incrocio AaBb per AaBb con assortimento indipendente e dominanza completa, indica su 16 le frequenze attese di entrambi i fenotipi dominanti, solo A dominante, solo B dominante e nessuno dominante.",[9,3,3,1])
add("SC","Una resistenza da 6 ohm in parallelo a una da 3 ohm è in serie con 4 ohm. Ai capi del circuito ci sono 18 V. Indica resistenza totale in ohm, corrente totale in ampere e potenza sulla resistenza da 3 ohm in watt.",[6,3,12])
add("SC","Bilancia la combustione completa del propano C3H8 + O2 -> CO2 + H2O. Indica i quattro minimi coefficienti interi positivi in ordine.",[1,5,3,4])

add("ICT","Quanti MiB occupano esattamente 3 GiB più 512 KiB? Restituisci il valore in KiB e poi in MiB, senza unità.",[3146240,3072.5])
add("ICT","IPv4 172.19.77.181/20. Indica indirizzo di rete, broadcast e numero di indirizzi host utilizzabili esclusi rete e broadcast.",["172.19.64.0","172.19.79.255",4094])
add("ICT","VLSM nella rete 10.1.8.0/22. Alloca subnet per 400, 180, 90 e 26 host, in ordine, sempre dal primo blocco libero, usando la subnet minima con rete e broadcast riservati. Fornisci le quattro reti in CIDR.",["10.1.8.0/23","10.1.10.0/24","10.1.11.0/25","10.1.11.128/27"])
add("ICT","8 dischi da 12 TB decimali. Indica capacità utili teoriche in TB per RAID6, RAID10 a coppie e RAID5 con un disco degli otto hot spare. Ignora metadati.",[72,48,72])
add("ICT","Su Linux senza ACL predefinite, umask 0027. Indica come stringhe di quattro cifre ottali i permessi risultanti da richieste 0666, 0777 e 0640.",["0640","0750","0640"])
add("ICT","Una VM dispone di 6 vCPU e di un limite CPU di 250000 microsecondi per periodo di 100000. Indica i core equivalenti massimi medi e i secondi CPU massimi in 80 s allineati ai periodi, senza burst.",[2.5,200])
add("ICT","Un link a 1 Gbit/s decimale ha efficienza utile 80%. Trasferimento di 40 GB decimali. Indica throughput in MB/s e durata in secondi.",[100,400])
add("ICT","Rotte 0.0.0.0/0 via A, 10.0.0.0/8 via B, 10.40.0.0/16 via C e 10.40.128.0/17 via D. Con longest prefix match indica le lettere per 10.40.127.9,10.40.128.1,10.41.0.7,11.0.0.1.",["C","D","B","A"])
add("ICT","PostgreSQL con semantica SQL standard. Su valori 2,2,NULL,5,NULL calcola COUNT(*), COUNT(x), COUNT(DISTINCT x), SUM(x) e COUNT(*) dopo filtro x NOT IN (2,NULL).",[5,3,2,9,0])
add("ICT","Indica in ordine i codici HTTP standard per Created, No Content, Not Modified, Conflict e Service Unavailable.",[201,204,304,409,503])

def solutions(items):
    return [list(x) for x in sorted(items)]


add("LG","Ordina A,B,C,D,E in fila da sinistra a destra. D subito dopo A, C prima di B, E non alle estremità e B dopo D. Elenca tutte le soluzioni come stringhe di cinque lettere in ordine lessicografico.",
    sorted("".join(p) for p in permutations("ABCDE") if p.index("D")==p.index("A")+1 and p.index("C")<p.index("B") and p[0]!="E"!=p[-1] and p.index("B")>p.index("D")))
add("LG","Cifre distinte A,B,C da 1 a 9. Il numero ABC supera CBA di 396 e A+B+C=15. Elenca tutte le terne [A,B,C] in ordine lessicografico.",
    solutions((a,b,c) for a,b,c in permutations(range(1,10),3) if a-c==4 and a+b+c==15))
add("LG","A dice che B mente. B dice che C mente. C dice che A e B sono di tipo diverso. Ognuno dice sempre il vero o sempre il falso. Elenca tutte le soluzioni [A,B,C] con 1 vero e 0 falso, in ordine lessicografico.",
    solutions((a,b,c) for a,b,c in product(range(2),repeat=3) if a==(not b) and b==(not c) and c==(a!=b)))
items=[(4,8),(5,11),(3,7),(6,13),(2,5),(7,16),(4,9)]
best=max((sum(items[i][1] for i in sub),-sum(items[i][0] for i in sub),tuple(-i for i in sub))
         for k in range(8) for sub in combinations(range(7),k)
         if sum(items[i][0] for i in sub)<=14 and not {1,5}.issubset(sub))
add("LG","Zaino di capacità 14. Articoli 1..7 (peso,valore) = (4,8),(5,11),(3,7),(6,13),(2,5),(7,16),(4,9). Ogni articolo al massimo una volta. Vietato scegliere insieme 2 e 6. Massimizza valore, poi minimizza peso, poi scegli la lista di indici crescenti lessicograficamente minore. Formato [valore,peso,[indici]].",
    [best[0],-best[1],[1-i for i in best[2]]])
add("LG","DAG con durate A=4 B=3 C=7 D=5 E=2 F=4. C dipende da A, D da A e B, E da C e D, F da D. Risorse illimitate, inizio a zero. Indica tempi minimi di fine per A,B,C,D,E,F.",[4,3,11,9,13,13])
add("LG","Quante sequenze binarie lunghe 10 hanno esattamente quattro 1, mai due 1 consecutivi, con primo e ultimo bit diversi? Un solo numero nell'array.",
    [sum(s.count("1")==4 and "11" not in s and s[0]!=s[-1] for s in (f"{i:010b}" for i in range(1024)))])
add("LG","Quattro persone impiegano 1,3,6,8 minuti per attraversare un ponte. Una torcia, massimo due persone, vale il tempo del più lento, serve la torcia anche per tornare. Tempo minimo per portare tutti dall'altro lato? Un solo intero.",[18])
add("LG","Trova tutte le coppie ordinate [x,y] di interi 1..20 con x<y, MCD 3 e x+y multiplo di 5. Ordine lessicografico.",
    solutions((x,y) for x,y in combinations(range(1,21),2) if gcd(x,y)==3 and (x+y)%5==0))
add("LG","Cinque attività ABCDE, una alla volta. A precede C e D, B precede D, E segue C e D. Indica numero di ordini validi, prima e ultima sequenza in ordine alfabetico (stringhe).",
    (lambda x:[len(x),x[0],x[-1]])(["".join(p) for p in permutations("ABCDE") if p.index("A")<p.index("C")<p.index("E") and max(p.index("A"),p.index("B"))<p.index("D")<p.index("E")]))
add("LG","Tra 1 e 120 inclusi considera gli interi divisibili per esattamente due fra 3, 4 e 5. Indica quanti sono e la loro somma.",
    (lambda x:[len(x),sum(x)])([i for i in range(1,121) if sum(i%d==0 for d in (3,4,5))==2]))

add("MA","Calcola MCD e mcm di 462, 1078 e 1540.",[gcd(462,1078,1540),lcm(462,1078,1540)])
add("MA","Prezzo 1250 euro. Sconti successivi 12% e 15%, poi applica per ipotesi il 22% sul netto. Indica netto e lordo in centesimi interi.",[93500,114070])
add("MA","Quanto valgono la somma dei quadrati e la somma dei cubi degli interi da 1 a 32 inclusi?",[sum(i**k for i in range(1,33)) for k in (2,3)])
add("MA","Due dadi equi a sei facce. Sapendo che la somma è almeno 9, probabilità che almeno un dado valga 6? Indica [numeratore,denominatore] ridotti.",[7,10])
add("MA","Rettangolo di perimetro 94 e area 510. Indica lato minore, maggiore e differenza.",[17,30,13])
add("MA","Sequenza a0=2, a1=3, a(n)=3*a(n-1)-2*a(n-2). Calcola a8, a12 e a16.",[1+2**i for i in (8,12,16)])
add("MA","Somma di una progressione aritmetica di 25 termini, primo termine -7 e ultimo 89. Indica ragione, termine numero 13 e somma.",[4,41,1025])
ways=comb(6,2)*comb(4,2)+comb(6,3)*4+comb(6,4)
add("MA","Urna con 6 palline rosse e 4 blu. Estrai 4 senza reinserimento. Probabilità di almeno due rosse come [numeratore,denominatore] ridotti.",
    [ways//gcd(ways,210),210//gcd(ways,210)])
add("MA","Per il polinomio x^3 - 6x^2 + 11x - 6 indica le tre radici crescenti seguite dal valore della derivata in x=4.",[1,2,3,11])
add("MA","Quanti numeri di cinque cifre distinte, composti solo da 0,1,2,3,4,5, sono divisibili per 6? Un intero nell'array.",
    [sum(p[0]!=0 and p[-1]%2==0 and sum(p)%3==0 for p in permutations(range(6),5))])

SQL_PREFIX = """Scrivi solo una SELECT SQLite, WITH ammessa. Tabelle clienti(id INTEGER PRIMARY KEY) e mov(id INTEGER PRIMARY KEY, cliente INTEGER, giorno TEXT, cent INTEGER, annullato INTEGER). Tutti i campi non nulli, cliente riferisce clienti.id, giorno ISO YYYY-MM-DD. Importi con segno già in centesimi interi. Includi solo movimenti con annullato=0 e giorno <= '2026-03-31'. Ordina per id cliente crescente. """
for code, question in enumerate([
    "Per ogni cliente anche senza righe restituisci id cliente, numero movimenti validi e somma cent, zero se assenti.",
    "Per cliente con movimenti validi restituisci id cliente e cent dell'ultimo movimento valido, a parità di giorno prevale id movimento maggiore.",
    "Per ogni cliente con somma valida strettamente negativa restituisci id cliente e valore assoluto della somma.",
    "Per ogni cliente anche senza righe restituisci id cliente e numero di giorni distinti con saldo giornaliero valido positivo.",
    "Per cliente con almeno due movimenti validi restituisci id cliente e id del secondo movimento valido in ordine di giorno crescente e poi id movimento crescente."
],1):
    add("SQL", SQL_PREFIX+question,code,"sql")

for block,key in [
    ("""a = [[0]] * 3
a[1].append(2)
b = a[:]
b[0] = [9]
a[2][0] += 3
out = [a,b]""", [[[3,2],[3,2],[3,2]],[[9],[3,2],[3,2]]]),
    ("""def acc(v, a=[]):
    a.append(v)
    return a
x = acc(1)
y = acc(2, [])
z = acc(3)
out = [x, y, z, x is z]""", [[1,3],[2],[1,3],True]),
    ("""f = [lambda: i for i in range(4)]
g = [lambda i=i: i*i for i in range(4)]
out = [[k() for k in f], [k() for k in g]]""", [[3,3,3,3],[0,1,4,9]]),
    ("""x = iter(range(8))
a = list(zip(x, x, x))
out = [a, list(x)]""", [[[0,1,2],[3,4,5]],[]]),
    ("""x = list(range(9))
x[1:7:2] = [9,8,7]
del x[-2:1:-2]
out = [x, x[::-2]]""", [[0,9,2,4,6,8],[8,4,9]])
]:
    add("PY","Python 3.11. Calcola out, convertendo tuple in array e booleani in booleani JSON.\n"+block+"\n",key)

for facts,q,expected in [
    ("Ordine R9. Creato il 2 aprile. Affidato al corriere il 4 aprile.","Qual è il giorno di consegna al destinatario?",None),
    ("Prodotto AX. Etichetta riporta 12 unità per cartone. Ordine di 7 cartoni completi.","Quante unità sono ordinate?",84),
    ("Server S. RAM installata 128 GiB, VM A 32 GiB, VM B 16 GiB.","Quanti GiB usa ora il sistema operativo host esclusivamente per sé?",None),
    ("Record K. Revisione 2 indica sede Roma. Revisione 3 annulla e sostituisce la 2 con sede Bari.","Qual è la sede valida?","Bari"),
    ("Registro parziale. Solo R1 e R2 sono elencati con 3 e 4 pezzi.","Quanti pezzi contiene R3?",None),
    ("Rapporto Q. Sensore A indica 31 gradi, sensore B indica 35 gradi. Entrambi sono tarati. Nessun altro dato.","Qual è la media aritmetica delle due letture in gradi?",33),
    ("Listino in euro. Prezzo lordo 122, nessuna aliquota specificata.","Quanto vale il prezzo netto?",None),
    ("Volo V7. Decollo pianificato 16:00 UTC e reale 16:45 UTC dello stesso giorno.","Quanti minuti di ritardo al decollo?",45),
    ("Catalogo. Piano Basic: 3 utenti. Piano Plus: 9 utenti. Il cliente Alfa usa il piano Pro.","Qual è il limite di utenti di Alfa?",None),
    ("Evento Z. Avvio 23:50 UTC del 10 maggio. Fine 00:25 UTC dell'11 maggio dello stesso anno.","Qual è la durata in minuti?",35)
]:
    add("HA", "Usa solo i dati forniti. Inserisci nell'array un singolo valore, senza unità, oppure null se non determinabile. "+facts+" "+q,[expected])
