"""Optional offscreen Qt test; no user database or new requirements."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from PySide6.QtWidgets import QApplication, QDialog
from domain.planning.spatial import SpatialPlan, SpatialRoom, Floor, SpatialObject
from ui_qt.dialogs.spatial_finance_dialog import SpatialFinanceDialog
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter
from ui_qt.screens.plans import PlansScreen


def main():
    qt=QApplication.instance() or QApplication([])
    with TemporaryDirectory() as tmp:
        app=QtAppPresenter(repo_root=tmp)
        app.scoped_candidate_pool_service.replace('technical',[{
            'id':'demo','name':'demo','scope':'technical','source':'ga',
            'components':[{'id':'srv','name':'srv','category':'server','source_category':'server',
                           'scope':'technical','component_type':'server','quantity':1,'price':1000,'max_power':100}],
            'totals':{'capital_cost':1000,'client_seats':1,'total_power_watts':100},
            'metrics':{'ga_score':1.0},'metadata':{'rank':1}}],source_label='demo',source_method='ga')
        app.run_ahp_for_candidate_pool('technical')
        app.run_pareto_for_candidate_pool('technical')
        app.run_hybrid_assessment('technical')
        rooms=RoomsPresenter(app)
        rooms.save_spatial_plan(SpatialPlan((Floor('f','Этаж'),),(SpatialRoom('r','f','Помещение',5,4,objects=(SpatialObject('srv','server',1,1),)),)))
        _,review=app.spatial_finance_context()
        assert review['can_confirm']
        dlg=SpatialFinanceDialog(app,review)
        dlg.show(); qt.processEvents()
        dlg.quantities[0].setValue(1)
        dlg.energy.setValue(1)
        dlg.ack.setChecked(True)
        dlg.confirm()
        assert dlg.result()==QDialog.DialogCode.Accepted
        assert app.prepare_cost_summary()['spatial_finance']['status']=='confirmed'
        screen=PlansScreen(app)
        screen.show(); qt.processEvents()
        screen.load_from_selection()
        assert screen.read_input().cost_source=='selection'
        assert abs(screen.read_input().one_time-app.prepare_cost_summary()['tco']['initial_investment'])<.01
        screen.close(); qt.processEvents()
    print('Spatial finance: review, confirmation and TCO UI OK')


if __name__=='__main__':
    main()
