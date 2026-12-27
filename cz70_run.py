"""Run the same 10.8 G pipeline for 70S in a separate interpreter/output folder."""
import os,sys
if __name__=='__main__':
    os.environ['CZ108_LEVEL']='70'
    if 'atom' in sys.argv:
        from cz70_atom import atomdata
        atomdata()
        sys.exit(0)
    from cz108 import prepare,build,ProcessPoolExecutor,LEVEL,OUT
    import cz108_average as avg
    from cz108_noise import modes_table
    names=['original','edge60','initial20','same60']
    assert LEVEL==70 and OUT.name=='cz108_70S'
    tasks=sys.argv[1:] or ['prep','maps','increments','verify','results']
    if 'prep' in tasks: prepare()
    if 'maps' in tasks: build(names,['quiet','total'])
    if 'increments' in tasks:
        with ProcessPoolExecutor(8) as pool:
            for name in names: modes_table(pool,name)
        avg.NAMES=names
        avg.doppler()
        avg.NAMES=names[:2]
    if 'verify' in tasks:
        from cz108_verify import check
        check()
    if 'results' in tasks:
        from cz108_results import make
        make()
