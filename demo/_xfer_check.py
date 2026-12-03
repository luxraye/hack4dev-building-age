import hashlib,sys
exp="ab34b117 843103b7 b5621afb 3bc47ff8 562cb62e d259d15d 95b02b0d f7f874da 34a33da3 7a387f4c 27ed7646 c1b80ccf 20a10ef7 25820dcc 7c8e8efa 07250e22 2696c92f c5a6bfa6 37d5feb0 c9edd9e9 8065c7f4 4637b58c fc73f5dd 0475912a a8da6500 a651c968 d356901a ce6aaeeb a0b2fb22 f52e9b86 dc175f1e 1ad3e6f8 b009e48a 575a2a61 6a09d332 7b2abdfa e38414a7 76de0fa0 f07e3bad d78529db 90c54532 2506c585 1aef9eac 17f1f633 6b8c53d8 c080ee84 a13d4ea7 a766309c 95dc5bc1".split()
i=int(sys.argv[1]); b=open(f'/home/claude/hack4dev-building-age/demo/_xfer/c{i}.txt').read().strip()
print(len(b))
for j in range(0,len(b),5000):
    k=i*8+j//5000; h=hashlib.sha256(b[j:j+5000].encode()).hexdigest()[:8]; print(k,h,'OK' if h==exp[k] else 'BAD '+exp[k])
