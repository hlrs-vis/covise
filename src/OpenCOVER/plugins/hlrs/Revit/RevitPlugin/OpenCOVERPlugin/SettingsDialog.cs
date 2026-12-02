using Autodesk.Revit.DB;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Data;
using System.Drawing;
using System.Text;
using System.Windows.Forms;
using Form = System.Windows.Forms.Form;

namespace OpenCOVERPlugin
{
   public partial class SettingsDialog : Form
   {
      private Document doc;
      public SettingsDialog(Document document)
        {
            InitializeComponent();
            this.doc = document;
        }
      public SettingsDialog()
        {
            InitializeComponent();
        }
        public string getHostname()
      {
         return CAVEhost.Text;
      }

        public void setHost(String s)
        { CAVEhost.Text = s; }
        public void setDoRotate(bool b)
        { doRotate.Checked = b; }   
        public void setWalkOnCeilings(bool b)
        { walkOnCeilings.Checked = b; }

        public void setCoordinateSystem(COVER.CoordSystem coordSystem)
        {
            CoordianteSystem.SelectedIndex = ((int)coordSystem-1);
        }
        public COVER.CoordSystem getCoordSystem()
        { return (COVER.CoordSystem)CoordianteSystem.SelectedIndex; }
        public bool getDoRotate()
        { return doRotate.Checked; }
        public bool getWalkOnCeilings()
        { return walkOnCeilings.Checked; }
        public String getHost()
        { return CAVEhost.Text; }

     

        private void SettingsDialog_Load(object sender, EventArgs e)
        {

        }

        private void checkBox1_CheckedChanged(object sender, EventArgs e)
        {

        }

        private void label2_Click(object sender, EventArgs e)
        {

        }

        private void Cancel_Click(object sender, EventArgs e)
        {
            Close();
        }

        private void Accept_Click(object sender, EventArgs e)
        {
            COVER.Instance.doRotate = doRotate.Checked;
            COVER.Instance.currentCoordSystem = (COVER.CoordSystem)(CoordianteSystem.SelectedIndex+1);
            COVER.Instance.CAVEHost = CAVEhost.Text;
            COVER.Instance.walkOnCeilings = walkOnCeilings.Checked;
            COVER.Instance.storeConnectionInfo(doc);
            Close();
        }

    }
}
