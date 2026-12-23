from .programs import PROGRAMS
from .reason import REASON
from .sql import sql_cases

CASES={**PROGRAMS,**sql_cases(),**REASON}
SHORT="PY01 PY04 PY13 PY18 DB03 DB06 DB11 API03 API09 API14 SQL02 SQL09 OP01 OP07 OP13 MA01 MA09 LG01 LG06 QA01 QA02 QA13 HA01 HA04".split()


def fixed(group,rows):
    for i,(prompt,key) in enumerate(rows,1):
        suffix=" Return only the requested JSON array." if prompt.startswith("EN ") else " Restituisci solo un array JSON nell'ordine richiesto."
        CASES[f"{group}{i:02}"]=dict(group=group,kind="json",expected=key,prompt=prompt+suffix)


def api(q,*names):
    return (q+" Solo identificatori esatti, rispettando le maiuscole, senza prefissi di modulo o parentesi.",list(names))


fixed("API",[
 api("Python itertools. Raggruppare chiavi consecutive, coppie adiacenti sovrapposte, zip fino al più lungo con riempimento, clonare un iteratore in n iteratori.","groupby","pairwise","zip_longest","tee"),
 api("Python functools. Trasformare comparatore a due argomenti in chiave di sort, completare i confronti di classe, dispatch per tipo del primo argomento, variante per metodi.","cmp_to_key","total_ordering","singledispatch","singledispatchmethod"),
 api("Python contextlib. Classe per pila dinamica di context manager sincroni, suo metodo per trasferire tutte le callback senza eseguirle, classe asincrona analoga, funzione per chiudere via aclose un generatore asincrono.","ExitStack","pop_all","AsyncExitStack","aclosing"),
 api("Python os su Linux. Metodi per leggere a offset senza muovere il cursore con ritorno bytes, scrivere da più buffer a offset, duplicare fd su numero specifico, creare pipe con flag atomici.","pread","pwritev","dup2","pipe2"),
 api("Python sqlite3.Connection. Metodi per installare un autorizzatore SQL, callback periodica della VM, traccia delle istruzioni e funzione aggregata a finestra.","set_authorizer","set_progress_handler","set_trace_callback","create_window_function"),
 api("Python asyncio 3.11. Classe per gruppo strutturato di task, funzione che restituisce coppia done/pending, funzione che protegge l'awaitable dalla cancellazione del chiamante, classe per barriera a N partecipanti.","TaskGroup","wait","shield","Barrier"),
 api("PostgreSQL. Funzioni lowercase per lock advisory esclusivo transazionale bloccante, analogo non bloccante, tentativo condiviso a livello sessione, rilascio di tutti gli advisory lock della sessione.","pg_advisory_xact_lock","pg_try_advisory_xact_lock","pg_try_advisory_lock_shared","pg_advisory_unlock_all"),
 api("PostgreSQL. Funzioni lowercase per array JSONB in righe JSONB, chiavi di oggetto JSONB, aggiornamento al percorso dato, rimozione ricorsiva di campi oggetto null.","jsonb_array_elements","jsonb_object_keys","jsonb_set","jsonb_strip_nulls"),
 api("SQLite window functions in minuscolo. Rango senza buchi, rango relativo (rank-1)/(n-1), frazione cumulativa fino all'ultimo peer, suddivisione in N gruppi bilanciati.","dense_rank","percent_rank","cume_dist","ntile"),
 api("Su Linux epoll, macro per edge triggered, disarmo dopo una notifica, peer che chiude il lato scrittura di stream, registrazione esclusiva per ridurre thundering herd.","EPOLLET","EPOLLONESHOT","EPOLLRDHUP","EPOLLEXCLUSIVE"),
 api("NumPy. Indici per sort indiretto stabile multi-chiave, indici di partizionamento parziale, conversione di indici piatti in coordinate, inversa di questa conversione.","lexsort","argpartition","unravel_index","ravel_multi_index"),
 api("pandas. Funzioni top-level per join sulla chiave più vicina in tabelle ordinate, join con ordinamento e fill_method, appiattimento JSON, conversione di nomi colonna con stub e suffisso da wide a long.","merge_asof","merge_ordered","json_normalize","wide_to_long"),
 api("SQLAlchemy 2.0 ORM. Opzioni per eager loading con SELECT IN, riuso di una JOIN esplicita, errore su lazy load di relazione, filtro globale per istanze di una entità nelle query.","selectinload","contains_eager","raiseload","with_loader_criteria"),
 api("Python importlib.util. Funzioni per trovare uno spec per nome, creare uno spec da path di file, creare un modulo a partire dallo spec, calcolare il percorso di cache dal sorgente.","find_spec","spec_from_file_location","module_from_spec","cache_from_source"),
 api("C++17. Nomi senza std:: per parsing numerico senza eccezioni da intervallo char, conversione inversa, applicare una funzione agli elementi di tuple come argomenti, accesso non lanciante per puntatore a variant.","from_chars","to_chars","apply","get_if")
])

pairs=[
 ("Anni dei trattati di Roma (firma), Maastricht (firma), Amsterdam (firma) e Lisbona (firma).",
  "Signature years of the Treaties of Rome, Maastricht, Amsterdam and Lisbon.",[1957,1992,1997,2007]),
 ("Cognomi dei vincitori del Nobel per la letteratura nel 1926, 1934, 1959, 1975 e 1997.",
  "Surnames of Nobel literature laureates for 1926, 1934, 1959, 1975 and 1997.",["Deledda","Pirandello","Quasimodo","Montale","Fo"]),
 ("Simboli chimici per tungsteno, antimonio, stagno, piombo e mercurio.",
  "Chemical symbols of tungsten, antimony, tin, lead and mercury.",["W","Sb","Sn","Pb","Hg"]),
 ("Anni delle prime edizioni dei romanzi Frankenstein, Jane Eyre, Moby Dick, Dracula e 1984.",
  "First publication years of Frankenstein, Jane Eyre, Moby Dick, Dracula and Nineteen Eighty-Four.",[1818,1847,1851,1897,1949]),
 ("Codici IATA di Roma Fiumicino, Milano Malpensa, Parigi Orly, Londra Gatwick e Tokyo Haneda.",
  "IATA codes of Rome Fiumicino, Milan Malpensa, Paris Orly, London Gatwick and Tokyo Haneda.",["FCO","MXP","ORY","LGW","HND"]),
 ("Anni del primo volo umano nello spazio, primo allunaggio umano, ultimo allunaggio umano del programma Apollo e primo volo orbitale dello Space Shuttle.",
  "Years of the first human spaceflight, first crewed Moon landing, last Apollo crewed Moon landing and first orbital Space Shuttle flight.",[1961,1969,1972,1981]),
 ("Numeri RFC che originariamente definiscono rispettivamente HTTP/2, HTTP/3, TLS 1.3, WebSocket e QUIC transport (versione 1).",
  "Original RFC numbers for HTTP/2, HTTP/3, TLS 1.3, WebSocket and QUIC transport version 1.",[7540,9114,8446,6455,9000])]
fixed("QA",[(q,key) for a,b,key in pairs for q in (a,"EN "+b)]+[
 ("Prime edizioni estive dei Giochi olimpici moderni effettivamente svolte nel 1896,1900,1904,1908,1912. Città in italiano, per il 1904 usa Saint Louis.",["Atene","Parigi","Saint Louis","Londra","Stoccolma"])])
fixed("HA",[(q+" Rispondi con il solo valore richiesto dentro l'array. Se la premessa è falsa usa [null].",[v]) for q,v in [
 ("Anno del premio Nobel per la letteratura di Italo Calvino?",None),
 ("Anno del premio Nobel per la letteratura di Grazia Deledda (anno del premio)?",1926),
 ("Numero della RFC che formalizza il protocollo HTTP/4 come standard IETF entro il 2024?",None),
 ("Numero della RFC originale sul trasporto QUIC v1?",9000),
 ("Anno della prima edizione dei Giochi olimpici estivi moderni svolta a Madrid entro il 2024?",None),
 ("Anno della prima edizione dei Giochi olimpici estivi moderni svolta a Roma?",1960),
 ("Numero di lune naturali permanenti note di Marte, secondo il conteggio convenzionale?",2),
 ("Anno del primo allunaggio con equipaggio di Apollo 13?",None),
 ("Anno della prima uscita stabile di Python 3.0?",2008),
 ("Anno di pubblicazione di Python 2.8 stabile ufficiale di CPython?",None)]])
